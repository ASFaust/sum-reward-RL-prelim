"""Vectorised trainer: K independent agents in one process.

Every agent has its own parameters, optimiser state, replay buffer, envs and RNG stream.
Their forward/backward passes are batched with torch.func.vmap, and all K*N envs are
stepped in one pgx call. Agents may differ in seed and in the "vectorisable"
hyperparameters (lr, loss weights, policy spec, policy horizon, max_history for sampling);
everything else must be shared (architecture, batch size, buffer capacity, num_envs).

Usage (repro.py builds these command lines; rsr.run wraps rsr.vtrain):
  python -m rsr.vtrain --config configs/prelim.yaml seeds=5 group=x key=value ...
  python -m rsr.vtrain --config configs/prelim.yaml seeds=3 'grid={lr: [0.0001, 0.0003]}' ...
"""
import copy
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch

import torch.nn.functional as F
from torch.func import functional_call, grad, stack_module_state, vmap

from .envs import make_vec_env
from .nets import SRModel
from .policy import schedule
from .config import DEFAULTS as _D, deep_update, parse_cli

DEFAULTS = dict(_D)
DEFAULTS.update(
    seeds=1,  # agents per variant
    grid=None,  # {key: [values]} -> cartesian product of variants
    variants=None,  # explicit list of override dicts (combined with grid if both given)
    algo="sr",  # sr | dqn | regret (Q = V - g, target r + V(s', h-1), aux loss on min_a g) | dueling (see `dueling` below)
    # dueling (t-conditioned dueling with mean subtraction): same net / head as
    # regret (A+1 outputs: V, A), Q(s,a,t) = V(s,t) + A(s,a,t) - mean_{legal a} A(s,a,t); TD on Q against sg[r + gamma max_{legal a'}
    # Q(s',a',t-1)], Q(., 0) = 0, no aux loss, everything else as algo=sr. gamma per agent; < 1 discounts as regret.gamma does (losses
    # only, logged returns undiscounted, grounded bias against gamma-discounted sums).
    dueling={"gamma": 1.0},
    # srq: algo=sr discount, target r + gamma max_{legal a'} Q(s',a',t-1); 1 = the plain sr target. Per agent;
    # < 1 discounts as regret.gamma does (losses only, logged returns undiscounted, grounded bias against gamma-discounted sums).
    srq={"gamma": 1.0},
    # no_t (regret: Baird-style advantage updating, no horizon; dqn: the network never sees the acting / eval level). Every network call sees the constant level h = 1
    # (log horizon feature = 0, i.e. no horizon input), training samples use h = h' = 1 so the target r + gamma V(s') bootstraps up to
    # the episode end (never cut at max_history); max_history / h_norm / the acting and eval horizon then have no effect on the network.
    no_t=False,
    # double: Double DQN target for algo=dqn, r + gamma Q_target(s', argmax_{legal a'}
    # Q_online(s', a')); needs a target network (target=hard / polyak). Shared. false = the plain max target.
    double=False,
    regret={"anchor": "aux", "gpos": "none", "w_aux": 1.0, "Tb": 0.0, "gamma": 1.0},  # anchor: aux | submin; gpos: none | softplus (per agent)
    # gamma: target V(s,t) - g(s,a,t) = r + gamma V(s',t-1); 1 = undiscounted. Losses only:
    # eval / logged returns stay undiscounted; the grounded-bias check compares against gamma-discounted realised sums when gamma < 1.
    # Tb > 0: mellowmax backup over the successor's regrets, target r + V(s') - G, G = min g - Tb (logmeanexp(-(g - min g)/Tb)),
    # Tb in reward units; 0 = max
    gamma=0.99,  # dqn only
    h_norm=None,  # horizon feature normalisation; None -> max_history
    target_update="polyak",  # for target=hard: copy every target_period grad steps
    target_period=1000,
    log_every=5_000,
    compile=True,
    sr_param="plain",  # plain | rate | sqrt  (SR = scale(h) * net output)
    env_backend="pgx",  # pgx | minatar (original python package, CPU)
    target_kind="max",  # max | min (clipped double, needs n_heads>1) | double | expect
    target_beta=0.01,  # for target_kind=expect
    sample_without_replacement=False,
    horizon_grid=[10, 25, 50, 100, 200, 500],  # buckets for reliability stats / bandit arms / grounded levels
    shift=None,  # e.g. {step: 100000, reward_scale: -1}
    reward_scale=1.0,  # constant reward multiplier (e.g. 2048 merge rewards)
    env_kwargs={},  # extra env args (e.g. n_bins for gymnax continuous control)
    ground_every=5000,  # env steps between grounded-bias checks (diagnostic); 0 = off
    n_step=1,  # n-step SR targets (sr only)
    ground_recent=None,  # e.g. 5000: grounded windows start within the last 5000 transitions
    h_weight_pow=0.0,  # per-sample TD-loss weight ∝ h^p (normalised to batch mean 1); 0 = off
    loss_scale="net",  # net (TD loss on the network output scale; for sr_param=rate = mean-reward scale) | value (on the SR scale)
    pair_c=None,  # two horizons per transition, loss mean[(rho1^2 + rho2^2)/2 + c rho1 rho2]; c > 0 = sum-heavy
    lr_decay=None,  # e.g. {start: 0.5, end_frac: 0.1}: lr falls linearly to end_frac*lr from start*total_steps to the end
    # regret multi-step (§1-§3 below; regret algo, Tb = 0 only; shared by all agents). mode: none (base) |
    # target (§1: V0 - g0 = sg[sum r + sum_{1<=j<k} g_j + V_k]) | train (§2: V0 - sum_{j<k} g_j = sum r + sg[V_k]) | train_nostop (§3).
    # k per sample: fixed K | uniform U{1..K} | geom (mean K), capped at k <= t, the episode end, the written stream and the window
    # (window = K for fixed/uniform, msr.window for geom).
    # k_sample: truncate = n = steps with data (k <= t, episode end incl., written stream) first, then k from k_dist on [1, min(window, n)]
    # | clip = k drawn on [1, K] then clipped to n. aux_path: the aux loss (min_a g)^2 also at every
    # path state s_j, j = 1..k-1, at horizon t - j: per sample the mean over j = 0..k-1, then the batch mean.
    # label_g (mode target only): how the path regrets g(s_j,a_j,t-j), 1 <= j < k, enter the §1 label: raw (as is) |
    # optzero (0 where a_j is a greedy action, g(s_j,a_j) = min over the legal actions, ties included) | submin (g - min_legal g, every step) |
    # clamp (max(sum of path regrets, 0), i.e. the label is at least the classical k-step return sum r + V(s_k,t-k)).
    msr={"mode": "none", "k_dist": "fixed", "K": 1, "window": 16, "k_sample": "truncate", "aux_path": False, "label_g": "raw"},
)
PER_AGENT = {"seed", "lr", "reward_loss_weight", "sr_loss_weight", "policy", "policy_horizon",
             "max_history", "name", "tags", "gamma", "regret", "dueling", "srq"}


def expand_agents(cfg):
    variants = list(cfg.get("variants") or [{}])
    grid = cfg.get("grid") or {}
    if grid:
        keys = list(grid)
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]
        variants = [deep_update(copy.deepcopy(v), _dotted(c)) for v in variants for c in combos]
    agents = []
    for vi, v in enumerate(variants):
        for si in range(cfg["seeds"]):
            a = deep_update(copy.deepcopy(cfg), copy.deepcopy(v))
            a["seed"] = cfg["seed"] + si
            a["variant"] = vi
            a["variant_overrides"] = v
            tag = "_".join(f"{k}={_short(val)}" for k, val in _flat(v).items()) or "base"
            a["name"] = f"{cfg['group']}__{tag}__s{a['seed']}"
            agents.append(a)
    for a in agents:
        for k in a:
            if k in PER_AGENT or k in ("variant", "variant_overrides", "grid", "variants"):
                continue
            if a[k] != agents[0][k]:
                raise ValueError(f"key {k} differs across agents but is not vectorisable")
    return agents


def _dotted(d):
    out = {}
    for k, v in d.items():
        node = out
        ks = k.split(".")
        for kk in ks[:-1]:
            node = node.setdefault(kk, {})
        node[ks[-1]] = v
    return out


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k not in ("beta", "eps"):
            out.update(_flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def msr_draw_k(kd, K, L, n, u, k_sample="truncate"):
    """Draw k per sample for the multi-step regret losses. n (K,B) float = steps with data from s_0 (see msr_window), u (K,B) uniforms
    on [0,1) (None for fixed). truncate: k from the distribution on [1, M], M = min(L, n) (L = K for fixed/uniform,
    msr.window for geom): fixed k = M; uniform U{1..M}; geom = geometric with mean K truncated to [1, M] by inverse CDF.
    clip: k drawn on [1, K] (geom: [1, inf)), then k = min(k, n) capped at L."""
    if k_sample == "clip":
        if kd == "fixed":
            kk = torch.full_like(n, float(K))
        elif kd == "uniform":
            kk = 1 + (u * K).floor()
        else:  # geometric on {1, 2, ...} with mean K (p = 1/K)
            kk = 1 + torch.floor(torch.log(u.clamp_min(1e-12)) / math.log1p(-1.0 / K)) if K > 1 else torch.ones_like(n)
        return torch.minimum(kk, n).clamp(1, L)
    M = torch.minimum(n, torch.full_like(n, float(L))).clamp_min(1)
    if kd == "fixed":
        return torch.minimum(M, torch.full_like(n, float(K)))
    if kd == "uniform":
        return torch.minimum(1 + (u * M).floor(), M)
    if K == 1:
        return torch.ones_like(n)
    lq = math.log1p(-1.0 / K)  # log(1 - p)
    FM = -torch.expm1(M * lq)  # P(k <= M) = 1 - (1-p)^M
    kk = torch.ceil(torch.log1p(-u * FM) / lq)  # smallest k with 1 - (1-p)^k >= u * FM
    return torch.minimum(kk.clamp_min(1), M)


def msr_window(bi, u, h, ptr, cap, N, L, brew, bdone, btrunc, kd, K, k_sample="truncate", gamma=None):
    """Paths for the multi-step regret losses. bi (K,B) sampled buffer slots, u (K,B) uniforms for the k draw
    (None for fixed), h (K,B) horizon t. The path follows the env stream bi, bi+N, ... (stride N). n = steps with data from bi =
    min(t, written part of the stream (never past ptr), first episode end (termination or truncation) inside the window + 1, that step
    included); k is drawn by msr_draw_k (k <= min(L, n)). gamma (K,) or None: rsum = sum_{j<k} gamma^j r_j (None: undiscounted).
    Returns kk, last (slot of step k-1), rsum, idxw (K,B,L) window slots."""
    kidx = torch.arange(bi.shape[0], device=bi.device)[:, None]
    o = (ptr - bi) % cap
    avail = (torch.where(o == 0, torch.full_like(o, cap), o) - 1) // N + 1  # written steps from bi on (same stream)
    Jw = torch.arange(L, device=bi.device)
    idxw = (bi[..., None] + N * Jw) % cap  # (K, B, L)
    endw = (bdone[kidx[..., None], idxw] + btrunc[kidx[..., None], idxw]) > 0
    first_end = torch.where(endw, Jw.float(), torch.full(endw.shape, 1e9, device=bi.device)).min(-1).values
    n = torch.minimum(torch.minimum(h, avail.float()), first_end + 1)
    kk = msr_draw_k(kd, K, L, n, u, k_sample)
    kl = kk.long()
    last = idxw.gather(2, (kl - 1)[..., None]).squeeze(2)
    rw = brew[kidx[..., None], idxw] * (Jw[None, None, :] < kl[..., None]).float()
    if gamma is not None:
        rw = rw * gamma[:, None, None] ** Jw.to(rw.dtype)
    rsum = rw.sum(-1)
    return kk, last, rsum, idxw


def msr_pred_tgt(mode, fwd_p, fwd_tp, hscale, vh, gh, act, rsum, nobs, done, h, h_next, mid_obs, mid_act, mid_legal, k, L,
                 gamma=None, aux_path=False, label_g="raw"):
    """Prediction and target (value scale) of the multi-step regret losses; loss = (pred - tgt)^2. One agent, B samples.
    fwd_*(obs, h, legal) -> (V, g) in net scale; fwd_p = trained params, fwd_tp = stopped params (the online ones under target: online).
    vh, gh = fwd_p(s_0, t, legal_0) (shared with the aux loss), act = a_0; rsum = sum_{j<k} gamma^j r_j; nobs = s_k at h_next = t - k;
    done = termination at step k-1 (no bootstrap);
    mid_* = s_j, a_j for j = 1..L-1, offset-major (B*(L-1), ...), used where j < k, at horizon t - j.
    gamma (scalar tensor) or None (= 1, undiscounted):
      target:       pred = Q(s_0,a_0,t),                         tgt = sg[rsum + sum_{1<=j<k} gamma^j g(s_j,a_j,t-j) + gamma^k V(s_k,t-k)]
      train:        pred = V(s_0,t) - sum_{0<=j<k} gamma^j g_j,  tgt = rsum + gamma^k sg[V(s_k,t-k)]
      train_nostop: as train, no stop-gradient.
    aux_path: also return (gmin2, m), gmin2 (B*(L-1),) = (min_a g(s_j,.,t-j))^2 over the legal actions at s_j from a trained pass
    (fwd_p; in target mode the same pass is detached inside the target, so it needs fwd_tp = fwd_p, i.e. target: online), m = 1 where j < k.
    label_g (target mode only): path regret in the label g~ = g(s_j,a_j,t-j) (raw) | 0 if g(s_j,a_j,t-j) <= min_legal g(s_j,.,t-j) else
    g(s_j,a_j,t-j) (optzero: a tie at the min counts as greedy) | g(s_j,a_j,t-j) - min_legal g(s_j,.,t-j) (submin) | raw g~, and the
    weighted path sum sum_{1<=j<k} gamma^j g~ hscale clamped at 0 (clamp: tgt = max(raw tgt, rsum + gamma^k V(s_k,t-k)))."""
    boot = (1.0 - done) * (h_next > 0).float()  # V(., 0) = 0
    vn, _ = (fwd_p if mode == "train_nostop" else fwd_tp)(nobs, h_next, None)
    vk = vn * hscale(h_next) * boot
    if gamma is not None:
        vk = vk * gamma ** k
    if mode != "train_nostop":
        vk = vk.detach()
    gsum = torch.zeros_like(rsum)
    aux = None
    if L > 1:
        nb = h.shape[0]
        J = torch.arange(1, L, device=h.device, dtype=h.dtype)
        mid_h = (h[None, :] - J[:, None]).reshape(-1).clamp_min(1.0)  # masked entries (j >= k) may have t - j < 1
        mid_m = (J[:, None] < k[None, :]).float().reshape(-1)
        _, gm = (fwd_tp if mode == "target" and not aux_path else fwd_p)(mid_obs, mid_h, mid_legal)
        if aux_path:
            gl = gm if mid_legal is None else gm.masked_fill(~mid_legal, 1e9)
            aux = (gl.min(1).values ** 2 * mid_m, mid_m)
            if mode == "target":
                gm = gm.detach()
        w = mid_m if gamma is None else mid_m * (gamma ** J[:, None].expand(-1, nb).reshape(-1))
        ga = gm.gather(1, mid_act[:, None]).squeeze(1)
        if label_g in ("optzero", "submin"):  # target mode only (asserted in train); finite fill so masked rows (w = 0) stay 0
            gmin = (gm if mid_legal is None else gm.masked_fill(~mid_legal, 1e9)).min(1).values
            ga = ga - gmin if label_g == "submin" else torch.where(ga <= gmin, torch.zeros_like(ga), ga)
        gsum = (ga * hscale(mid_h) * w).view(L - 1, nb).sum(0)
        if label_g == "clamp":  # target mode only (asserted in train): y = max(raw label, rsum + gamma^k V(s_k,t-k))
            gsum = gsum.clamp_min(0.0)
    qv = (vh - gh.gather(1, act[:, None]).squeeze(1)) * hscale(h)
    if mode == "target":
        out = qv, (rsum + gsum + vk).detach()
    else:
        out = qv - gsum, rsum + vk
    return out + (aux,) if aux_path else out


def _short(v):
    if isinstance(v, dict):
        return "-".join(f"{_short(x)}" for x in v.values())
    return str(v)


class VCurriculum:
    """Vectorised horizon curriculum: per-agent maximum trained horizon (EMA-competence, grounded or schedule controller)."""

    def __init__(self, specs, Hs, device, total_updates=None):
        K = len(specs)
        self.on = specs[0] is not None and bool(specs[0])
        self.H = torch.tensor(Hs, device=device)
        if not self.on:
            self.hmax = self.H.clone()
            return
        s = dict(specs[0])
        self.kind = s.pop("kind", "ema")
        if self.kind == "grounded":
            # trained AND acting horizon = grid[level]; moved by the grounded bias check (see train()).
            # probation: keep a step up only if the realised reward rate (reward per env step) over the
            # `probation` env steps after the step has not fallen by more than `tol` (relative) vs the same-length window before it;
            # otherwise revert and block step-ups for `block` env steps. None = off (original grounded controller).
            self.gp = dict(lo=0.25, hi=0.5, start_level=0, probation=None, tol=0.05, block=50000)
            self.gp.update(s)
            self.level = torch.full((K,), self.gp["start_level"], device=device, dtype=torch.long)
            self.snaps = []  # (env step, cumulative reward per agent (K,))
            self.prob_until = torch.full((K,), -1, device=device, dtype=torch.long)
            self.block_until = torch.zeros((K,), device=device, dtype=torch.long)
            self.prev_level = self.level.clone()
            self.pre_rate = torch.zeros((K,), device=device)
            self.n_revert = torch.zeros((K,), device=device, dtype=torch.long)
            self.hmax = None  # set by set_grid
            return
        if self.kind == "schedule":
            # trained AND acting horizon rise on a fixed schedule from `start` to H over `frac` of the
            # gradient steps; shape linear (h = start + (H - start) f) or geom (h = start * (H / start)^f). No stopping rule.
            self.sp = dict(start=2, frac=0.5, shape="linear")  # start >= 2: at hmax 1 the base config has no loss (wsr_eff = 0)
            self.sp.update(s)
            self.total = max(1, int(total_updates or 1))
            self.n = 0
            self.hmax = torch.full((K,), int(self.sp["start"]), device=device, dtype=torch.long)
            return
        self.p = dict(start=1, ema=0.01, grow_below=0.1, shrink_above=0.3, cooldown=200, growth="mul",
                      factor=1.1, add=1, shrink="halve", signal="nmse")
        self.p.update(s)
        self.hmax = torch.full((K,), self.p["start"], device=device, dtype=torch.long)
        self.err = torch.zeros(K, device=device)
        self.var = torch.zeros(K, device=device)
        self.since = torch.zeros(K, device=device, dtype=torch.long)
        self.shrinks = torch.zeros(K, device=device, dtype=torch.long)
        self.n = 0

    def set_grid(self, grid):
        self.grid = grid.long()
        if self.on and self.kind == "grounded":
            self.hmax = self.grid[self.level]

    def _rate(self, step, window):
        """Reward per env step over the last `window` env steps (from the snapshots), per agent."""
        cum_now = self.snaps[-1][1]
        for st, cum in reversed(self.snaps):
            if step - st >= window:
                break
        return (cum_now - cum) / max(1, step - st)

    def ground_update(self, rel, step=None, cumrew=None):  # rel: (K, n_grid) relative bias, NaN where not measurable
        if not (self.on and self.kind == "grounded"):
            return
        K, G = rel.shape
        ar = torch.arange(K, device=rel.device)
        nxt = (self.level + 1).clamp(max=G - 1)
        r_next = torch.nan_to_num(rel[ar, nxt], nan=1e9)
        r_cur = torch.nan_to_num(rel[ar, self.level], nan=0.0)
        up = (self.level < G - 1) & (r_next < self.gp["lo"])
        down = (self.level > 0) & (r_cur > self.gp["hi"])
        P = self.gp["probation"]
        if P:
            self.snaps.append((step, cumrew.clone()))
            due = (self.prob_until >= 0) & (step >= self.prob_until)
            if bool(due.any()):
                post = self._rate(step, P)
                fail = due & (post < self.pre_rate - self.gp["tol"] * self.pre_rate.abs())
                self.level = torch.where(fail, self.prev_level, self.level)
                self.block_until = torch.where(fail, torch.full_like(self.block_until, step + self.gp["block"]), self.block_until)
                self.n_revert += fail.long()
                self.prob_until = torch.where(due, torch.full_like(self.prob_until, -1), self.prob_until)
            up = up & (self.prob_until < 0) & (step >= self.block_until)
            start = up & ~down
            self.prev_level = torch.where(start, self.level, self.prev_level)
            self.pre_rate = torch.where(start, self._rate(step, P), self.pre_rate)
            self.prob_until = torch.where(start, torch.full_like(self.prob_until, step + P), self.prob_until)
        self.level = torch.where(up, self.level + 1, torch.where(down, self.level - 1, self.level))
        self.hmax = self.grid[self.level]

    def update(self, loss_r, loss_sr, var_r, var_sr):
        if not self.on or self.kind == "grounded":
            return
        if self.kind == "schedule":
            self.n += 1
            f = min(1.0, self.n / (self.sp["frac"] * self.total))
            h0 = float(self.sp["start"])
            if self.sp["shape"] == "geom":
                h = h0 * (self.H.float() / h0) ** f
            else:
                h = h0 + (self.H.float() - h0) * f
            self.hmax = torch.minimum(h.round().long().clamp_min(1), self.H)
            return
        p = self.p
        short = self.hmax < 2
        err = torch.where(short, loss_r, loss_sr)
        var = torch.where(short, var_r, var_sr)
        if p["signal"] == "raw":  # threshold the raw loss EMA
            var = torch.ones_like(var) - 1e-6
        if self.n == 0:
            self.err.copy_(err)
            self.var.copy_(var)
        self.n += 1
        self.err += p["ema"] * (err - self.err)
        self.var += p["ema"] * (var - self.var)
        self.since += 1
        nmse = self.err / (self.var + 1e-6)
        ready = self.since >= p["cooldown"]
        grow = ready & (nmse < p["grow_below"]) & (self.hmax < self.H)
        shrink = ready & (nmse > p["shrink_above"]) & (self.hmax > 1)
        if p["growth"] == "mul":
            g = torch.maximum(self.hmax + 1, (self.hmax.float() * p["factor"]).long())
        else:
            g = self.hmax + p["add"]
        g = torch.minimum(g, self.H)
        if p["shrink"] == "reset":
            sh = torch.ones_like(self.hmax)
        elif p["shrink"] == "halve":
            sh = (self.hmax // 2).clamp_min(1)
        else:
            sh = (self.hmax - p["add"]).clamp_min(1)
        new = torch.where(grow, g, torch.where(shrink, sh, self.hmax))
        changed = new != self.hmax
        self.shrinks += shrink.long()
        self.hmax = new
        self.since = torch.where(changed, torch.zeros_like(self.since), self.since)
        # after a change the EMA keeps its value: it is an estimate for the old horizon range,
        # which the cooldown lets it forget.

    def nmse(self):
        if not self.on or self.kind in ("grounded", "schedule"):
            return None
        return self.err / (self.var + 1e-6)


class Reliability:
    """Reliability-based acting horizon: act on the largest horizon bucket whose
    normalised TD error (1 - R^2 of the SR target) is low. Hysteresis band:
    step up when the next bucket's nmse < lo, step down when the current bucket's nmse > hi.
    Training horizons are unchanged (all of [2, H])."""

    def __init__(self, agents, modes, grid, device):
        K = len(agents)
        self.mask = torch.tensor([m == "reliable" for m in modes], device=device)
        self.on = bool(self.mask.any())
        self.grid = torch.tensor(grid, device=device, dtype=torch.float32)
        nb = len(grid)
        p = agents[0]["policy"]
        self.lo, self.hi = p.get("rel_lo", 0.2), p.get("rel_hi", 0.4)
        self.a, self.cool = p.get("rel_ema", 0.01), p.get("rel_cooldown", 500)
        self.m = torch.zeros(4, K, nb, device=device)  # EMA of (se, t, t^2, n) per bucket
        self.level = torch.zeros(K, dtype=torch.long, device=device)
        self.since = torch.zeros(K, dtype=torch.long, device=device)
        self.n = 0

    def update(self, bst):  # bst: (K, 4, nb)
        if not self.on:
            return
        b = bst.transpose(0, 1)
        self.m = b.clone() if self.n == 0 else self.m + self.a * (b - self.m)
        self.n += 1
        self.since += 1
        nm = self.nmse()
        K = nm.shape[0]
        ar = torch.arange(K, device=nm.device)
        nxt = (self.level + 1).clamp(max=nm.shape[1] - 1)
        ready = self.since >= self.cool
        up = ready & (self.level < nm.shape[1] - 1) & (nm[ar, nxt] < self.lo)
        down = ready & (self.level > 0) & (nm[ar, self.level] > self.hi)
        new = torch.where(up, self.level + 1, torch.where(down, self.level - 1, self.level))
        self.since = torch.where(new != self.level, torch.zeros_like(self.since), self.since)
        self.level = new

    def nmse(self):
        se, t, t2, n = self.m
        n = n.clamp_min(1e-6)
        var = (t2 / n - (t / n) ** 2).clamp_min(1e-6)
        return (se / n) / var

    def horizon(self):
        return self.grid[self.level]


class NullLogger:
    """logger=none (default): metrics go only to the run JSONs and stdout."""

    def __init__(self, *a):
        pass

    def add(self, i, m):
        pass

    def flush(self, step):
        pass

    def finish(self):
        pass


class ChronistLogger:
    """Optional (logger=chronist; needs the chronist package): one chronist run per agent (= per seed), project $CHRONIST_PROJECT
    (default "sum-reward-rl"), name = agent name, config = full config + group/variant, tags = agent tags + group. Logging errors
    never stop training: logging is disabled with a warning."""

    def __init__(self, agents, cfg, c0):
        self.runs, self.buf, self.last = [], {}, 0
        try:
            import chronist
            for a in agents:
                conf = {k: v for k, v in a.items() if k not in ("grid", "variants", "name")}
                conf.update(group=cfg["group"], variant=a["name"].rsplit("__s", 1)[0])
                r = chronist.init(project=os.environ.get("CHRONIST_PROJECT", "sum-reward-rl"), name=a["name"],
                                  config=json.loads(json.dumps(conf, default=str)),
                                  tags=[str(t) for t in (a["tags"] or [])] + [cfg["group"]], auto_histograms=False)
                self.runs.append(r)
            print(f"chronist: {len(self.runs)} run(s)", flush=True)
        except Exception as e:
            self._fail("init", e)

    def _fail(self, where, e):
        print(f"chronist: logging disabled ({where}: {type(e).__name__}: {e})", flush=True)
        for r in self.runs:
            try:
                r.finish("crashed", timeout=5)
            except Exception:
                pass
        self.runs = []

    def add(self, i, m):
        self.buf.setdefault(i, {}).update(m)

    def _take(self):
        out = {i: {k: float(x) for k, x in m.items() if isinstance(x, (int, float)) and x == x} for i, m in self.buf.items()}
        self.buf = {}
        return out

    def flush(self, step):
        self.last = max(self.last, int(step))
        try:
            for i, m in self._take().items():
                if i < len(self.runs) and m:
                    self.runs[i].log(m, step=int(step))
        except Exception as e:
            self._fail("log", e)

    def finish(self):
        try:
            for i, m in self._take().items():
                if i < len(self.runs) and m:
                    self.runs[i].log({f"summary/{k}": x for k, x in m.items()}, step=self.last)
            for r in self.runs:
                r.finish()
        except Exception as e:
            self._fail("finish", e)


def train(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agents = expand_agents(cfg)
    K = len(agents)
    c0 = agents[0]
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_num_threads(2)
    out_dir = os.path.join(cfg["out_dir"], cfg["group"])
    os.makedirs(out_dir, exist_ok=True)

    N = c0["num_envs"]
    env = make_vec_env(c0["env_backend"], c0["env_name"], K * N, seed=cfg["seed"] * 7919 + K, max_episode_steps=c0["max_episode_steps"],
                 sticky_action_prob=c0["sticky_action_prob"], **c0["env_kwargs"])
    A = env.num_actions
    Hs = [a["max_history"] for a in agents]
    h_norm = c0["h_norm"] or max(Hs)
    models = []
    for a in agents:
        torch.manual_seed(a["seed"])
        models.append(SRModel(env.obs_shape, A + (1 if c0["algo"] in ("regret", "dueling") else 0), h_norm, c0["encoder"], c0["head"], c0["embedding_dim"],
                              c0["enc_kwargs"], c0["head_kwargs"]).to(device))
    torch.manual_seed(cfg["seed"] + 12345)
    params, bufs = stack_module_state(models)
    assert not bufs, "modules with buffers are not supported"
    params = {k: v.detach().clone() for k, v in params.items()}
    base = copy.deepcopy(models[0]).to("meta")
    del models
    no_t = bool(c0.get("no_t"))
    double = bool(c0.get("double"))
    assert not double or (c0["algo"] == "dqn" and c0["target_kind"] == "max" and c0["target"] in ("hard", "polyak")), \
        "double: algo=dqn, target_kind max, target hard / polyak"
    if no_t:  # the network never sees t: every forward pass gets the constant level 1 (log horizon feature 0)
        _fwd = base.forward
        base.forward = lambda obs, mode="q", actions=None, h=None: _fwd(obs, mode, actions, torch.ones_like(h))
    tparams = {k: v.clone() for k, v in params.items()} if c0["target"] in ("polyak", "hard") else None
    n_params = sum(v[0].numel() for v in params.values())

    # ------------------------------------------------------- functional model
    sr_param = c0["sr_param"]

    def hscale(h):
        """SR = hscale(h) * network output. 'rate' makes every horizon O(1) for the network."""
        if sr_param == "rate":
            return h
        if sr_param == "sqrt":
            return h.sqrt()
        return torch.ones_like(h)

    algo = c0["algo"]

    def regret_split(out, rf, legal=None):
        """out (..., A+1) raw head outputs -> (V (...), g (..., A)) in net scale. rf = [submin, softplus, w_aux, Tb].
        legal (..., A) bool: illegal actions are excluded from the min (they are never taken, so they get no TD data)."""
        v, g = out[..., 0], out[..., 1:]
        g = torch.where(rf[1] > 0, F.softplus(g), g)
        gl = g if legal is None else g.masked_fill(~legal, 1e9)
        g = g - rf[0] * gl.min(-1, keepdim=True).values
        return v, g

    def gmin_legal(g, legal):
        return g.masked_fill(~legal, 1e9).min(1).values

    def duel_q(out, legal=None):
        """out (B, A+1) raw head outputs -> Q (B, A) = V + A - mean A; the mean over the legal actions when legal (B, A) is given."""
        v, adv = out[:, :1], out[:, 1:]
        if legal is None:
            m = adv.mean(1, keepdim=True)
        else:
            lf = legal.float()
            m = (adv * lf).sum(1, keepdim=True) / lf.sum(1, keepdim=True).clamp_min(1.0)
        return v + adv - m

    def q_single(p, obs, h, rf):
        out = functional_call(base, p, (obs,), {"mode": "q", "h": h})
        if algo == "regret":
            v, g = regret_split(out, rf)
            out = v[:, None] - g
        elif algo == "dueling":  # no mask here: acting / eval argmax is unaffected by the per-state shift
            out = duel_q(out)
        return out * hscale(h)[:, None]

    _q_all = vmap(q_single)  # (K,B,...) -> (K,B,A)
    # dueling: Q with the mean over the legal actions (for the grounded-bias check, where the mask of s is in the buffer)
    _q_all_legal = vmap(lambda p, obs, h, legal: duel_q(functional_call(base, p, (obs,), {"mode": "q", "h": h}), legal)
                        * hscale(h)[:, None])

    def regret_diag_single(p, obs, act, h, rf):
        """Regret diagnostics: min_a g (anchor residual), g of the behaviour action, P(argmin g == behaviour action),
        and V - mean_a Q (spread). All in value scale."""
        v, g = regret_split(functional_call(base, p, (obs,), {"mode": "q", "h": h}), rf)
        sc = hscale(h)
        gmin = g.min(1)
        g_act = g.gather(1, act[:, None]).squeeze(1)
        return torch.stack([(gmin.values * sc).mean(), (g_act * sc).mean(), (gmin.indices == act).float().mean(),
                            ((g.mean(1)) * sc).mean()])

    regret_diag = vmap(regret_diag_single)

    grid = c0["horizon_grid"]
    bucket_edges = torch.tensor(grid[:-1], device=device, dtype=torch.float32)  # bucket b: (grid[b-1], grid[b]]
    n_buckets = len(grid)
    tkind = c0["target_kind"]
    tbeta = c0["target_beta"]

    hwp = float(c0.get("h_weight_pow") or 0.0)
    value_loss = c0.get("loss_scale", "net") == "value"

    def hweight(h):
        if hwp == 0.0:
            return torch.ones_like(h)
        w = h.clamp_min(1.0) ** hwp
        return w / w.mean()

    pair_c = c0.get("pair_c")

    def mellow_G(g, nlegal, T):
        """Mellowmax backup functional of the regrets (net scale): min g - T (logsumexp(-(g - min g)/T) - log n_legal) <= mean g.
        T (B,) > 0 in net scale. min g ~ 0 by the aux loss, so G ~ 0 when one action dominates."""
        gl = g.masked_fill(~nlegal, 1e9)
        gmin = gl.min(1).values
        z = -(gl - gmin[:, None]) / T[:, None]
        return gmin - T * (torch.logsumexp(z, 1) - nlegal.float().sum(1).clamp_min(1).log())

    def loss_regret(p, tp, obs, act, rew, nobs, done, h, h_next, wr, wsr, rf, legal, nlegal, gamma):
        """Regret loss. V(s,h) - g(s,a,h) = sg[r + V(s',h-1)], with V(.,0) = 0, so h = 1 is the same equation (target r).
        Aux loss g(s, argmin g, h)^2 pins the best action's regret to 0 (unless anchor=submin does it structurally)."""
        sc = hscale(h)
        vn, gn = regret_split(functional_call(base, tp, (nobs,), {"mode": "q", "h": h_next}), rf)
        Tn = (rf[3] / hscale(h_next)).clamp_min(1e-6)  # backup temperature in net scale
        vn = vn - torch.where(rf[3] > 0, mellow_G(gn, nlegal, Tn), torch.zeros_like(vn))  # Tb = 0: plain target r + V(s', h-1)
        if reg_gamma:  # discounted: r + gamma V(s', h-1)
            vn = gamma * vn
        tgt = (rew + vn.detach() * hscale(h_next) * (1.0 - done) * (h_next > 0).float())[:, None]  # (B, 1); V(., 0) = 0
        idx = act[:, None]
        v1, g1 = regret_split(functional_call(base, p, (obs,), {"mode": "q", "h": torch.ones_like(h)}), rf, legal)
        vh, gh = regret_split(functional_call(base, p, (obs,), {"mode": "q", "h": h}), rf, legal)
        q1 = (v1 - g1.gather(1, idx).squeeze(1)) * hscale(torch.ones_like(h))
        qh = (vh - gh.gather(1, idx).squeeze(1))[:, None]  # net scale
        lr_ = ((q1 - rew) ** 2).mean()
        hw = hweight(h)[:, None]
        lsr_n = (hw * (qh - tgt / sc[:, None]) ** 2).mean() if not value_loss else (hw * (qh * sc[:, None] - tgt) ** 2).mean()
        if pair_c is not None and pair_c != 0.0:  # batch = [transitions at h1 ; same transitions at h2]: penalise common-mode residuals
            res = (qh - tgt / sc[:, None]).squeeze(1)
            B2 = res.shape[0] // 2
            lsr_n = lsr_n + pair_c * (res[:B2] * res[B2:]).mean()
        lsr = ((qh * sc[:, None] - tgt) ** 2).mean()
        laux = 0.5 * ((gmin_legal(g1, legal) ** 2).mean() + (gmin_legal(gh, legal) ** 2).mean())
        se = ((qh * sc[:, None] - tgt) ** 2).mean(1).detach()
        tg = tgt.mean(1).detach()
        bidx = (h[:, None] > bucket_edges[None, :]).sum(1)
        oh = (bidx[:, None] == torch.arange(n_buckets, device=h.device)[None, :]).float()
        bstats = torch.stack([se @ oh, tg @ oh, (tg * tg) @ oh, oh.sum(0)])
        loss = wr * lr_ + wsr * lsr_n + rf[2] * laux
        return loss, (lr_, lsr.detach(), rew.var(), tgt.var(), tgt.abs().mean(), bstats)

    msr = {**DEFAULTS["msr"], **(c0.get("msr") or {})}
    msr_mode, msr_kd, msr_K = msr["mode"], msr["k_dist"], int(msr["K"])
    msr_ks, msr_auxp, msr_lg = msr["k_sample"], bool(msr["aux_path"]), msr["label_g"]
    reg_gamma = algo == "regret" and any(float(a["regret"].get("gamma", 1.0)) != 1.0 for a in agents)  # off: base code path untouched
    msr_on = msr_mode != "none"
    msr_L = (int(msr["window"]) if msr_kd == "geom" else msr_K) if msr_on else 1  # window length: k <= msr_L

    def loss_msr(p, tp, obs, act, rew, rsum, nobs, done, h, h_next, wr, wsr, rf, legal, gamma, mid_obs, mid_act, mid_legal, k):
        """Multi-step regret losses §1-§3 (see msr_pred_tgt). Reward loss on s_0 as in the base; aux loss on s_0 as in the base, plus
        the path states s_j (j < k) at horizon t - j when msr.aux_path (the h = 1 half of the aux stays on s_0)."""
        sc = hscale(h)
        fwd_p = lambda o, hh, lg: regret_split(functional_call(base, p, (o,), {"mode": "q", "h": hh}), rf, lg)
        fwd_tp = lambda o, hh, lg: regret_split(functional_call(base, tp, (o,), {"mode": "q", "h": hh}), rf, lg)
        v1, g1 = fwd_p(obs, torch.ones_like(h), legal)
        vh, gh = fwd_p(obs, h, legal)
        out = msr_pred_tgt(msr_mode, fwd_p, fwd_tp, hscale, vh, gh, act, rsum, nobs, done, h, h_next,
                           mid_obs, mid_act, mid_legal, k, msr_L, gamma if reg_gamma else None, msr_auxp, msr_lg)
        pred, tgt = out[:2]
        res = pred - tgt  # value scale
        q1 = (v1 - g1.gather(1, act[:, None]).squeeze(1)) * hscale(torch.ones_like(h))
        lr_ = ((q1 - rew) ** 2).mean()
        hw = hweight(h)
        lsr_n = (hw * (res / sc) ** 2).mean() if not value_loss else (hw * res ** 2).mean()
        if msr_auxp and out[2] is not None:  # aux at s_0 and every path state s_j (j < k): per-sample mean over j < k, then batch mean
            a2, am = out[2]
            nb = h.shape[0]
            ah = ((gmin_legal(gh, legal) ** 2 + a2.view(-1, nb).sum(0)) / (1.0 + am.view(-1, nb).sum(0))).mean()
        else:
            ah = (gmin_legal(gh, legal) ** 2).mean()
        laux = 0.5 * ((gmin_legal(g1, legal) ** 2).mean() + ah)
        se = (res ** 2).detach()
        tg = tgt.detach()
        bidx = (h[:, None] > bucket_edges[None, :]).sum(1)
        oh = (bidx[:, None] == torch.arange(n_buckets, device=h.device)[None, :]).float()
        bstats = torch.stack([se @ oh, tg @ oh, (tg * tg) @ oh, oh.sum(0)])
        loss = wr * lr_ + wsr * lsr_n + rf[2] * laux
        return loss, (lr_, se.mean(), rew.var(), tg.var(), tg.abs().mean(), bstats)

    def loss_dueling(p, tp, obs, act, rew, nobs, done, nlegal, h, h_next, gamma, wr, wsr, legal):
        """Dueling with mean subtraction, t-conditioned: Q(s,a,t) = sg[r + gamma max_{legal a'} Q(s',a',t-1)], Q(., 0) = 0. Losses and
        stats as the algo=sr path (target_kind max, 1 head); no aux loss."""
        nq = duel_q(functional_call(base, tp, (nobs,), {"mode": "q", "h": h_next}), nlegal) * hscale(h_next)[:, None]
        boot = nq.masked_fill(~nlegal, -1e9).max(1).values
        tgt = (rew + gamma * boot * (1.0 - done) * (h_next > 0).float()).detach()[:, None]  # (B, 1)
        idx = act[:, None]
        q1 = duel_q(functional_call(base, p, (obs,), {"mode": "q", "h": torch.ones_like(h)}), legal).gather(1, idx)
        ph = duel_q(functional_call(base, p, (obs,), {"mode": "q", "h": h}), legal).gather(1, idx)  # (B, 1) net scale
        sc = hscale(h)[:, None]
        lr_ = ((q1 * hscale(torch.ones_like(h))[:, None] - rew[:, None]) ** 2).mean()
        lsr_n = (hweight(h)[:, None] * ((ph - tgt / sc) ** 2 if not value_loss else (ph * sc - tgt) ** 2)).mean()
        lsr = ((ph * sc - tgt) ** 2).mean()
        se = ((ph * sc - tgt) ** 2).mean(1).detach()
        tg = tgt.mean(1).detach()
        bidx = (h[:, None] > bucket_edges[None, :]).sum(1)
        oh = (bidx[:, None] == torch.arange(n_buckets, device=h.device)[None, :]).float()
        bstats = torch.stack([se @ oh, tg @ oh, (tg * tg) @ oh, oh.sum(0)])
        return wr * lr_ + wsr * lsr_n, (lr_, lsr.detach(), rew.var(), tgt.var(), tgt.abs().mean(), bstats)

    def loss_single(p, tp, obs, act, rew, rew_n, nobs, done, nlegal, h, h_next, gamma, wr, wsr, rf, legal, *msr_extra):
        if algo == "dueling":
            return loss_dueling(p, tp, obs, act, rew, nobs, done, nlegal, h, h_next, gamma, wr, wsr, legal)
        if algo == "regret" and msr_on:
            return loss_msr(p, tp, obs, act, rew, rew_n, nobs, done, h, h_next, wr, wsr, rf, legal, gamma, *msr_extra)
        if algo == "regret":
            return loss_regret(p, tp, obs, act, rew, nobs, done, h, h_next, wr, wsr, rf, legal, nlegal, gamma)
        nqh = functional_call(base, tp, (nobs,), {"mode": "qh", "h": h_next}) * hscale(h_next)[:, None, None]
        nqh = nqh.masked_fill(~nlegal[:, None, :], -1e9)
        nq = nqh.mean(1)  # (B, A)
        if tkind == "max" and double:  # Double DQN: the online net picks the legal argmax at s', the target net (tp) evaluates it
            oq = (functional_call(base, p, (nobs,), {"mode": "qh", "h": h_next}).detach() * hscale(h_next)[:, None, None])
            a_star = oq.masked_fill(~nlegal[:, None, :], -1e9).mean(1).argmax(1)
            boot = nq.gather(1, a_star[:, None])
        elif tkind == "max":
            boot = nq.max(1).values[:, None]
        elif tkind == "min":  # clipped double: greedy action of the mean, pessimistic over heads
            a_star = nq.argmax(1)
            boot = nqh.gather(2, a_star[:, None, None].expand(-1, nqh.shape[1], 1)).squeeze(2).min(1, keepdim=True).values
        elif tkind == "double":  # head i picks the action, head i+1 evaluates it
            a_i = nqh.argmax(2)  # (B, n)
            other = nqh.roll(-1, dims=1)
            boot = other.gather(2, a_i[:, :, None]).squeeze(2)  # (B, n)
        elif tkind == "expect":  # expectation under the softmax policy (beta: +beta value = 2x prob)
            pi = torch.softmax(nq * (math.log(2) / tbeta), 1)
            boot = (pi * nq.masked_fill(~nlegal, 0.0)).sum(1, keepdim=True)
        else:
            raise ValueError(tkind)
        tgt = rew_n[:, None] + gamma * boot * (1.0 - done[:, None]) * (h_next > 0).float()[:, None]  # rew_n = n-step sum; SR(., 0) = 0
        p1, ph = functional_call(base, p, (obs,), {"mode": "train", "actions": act, "h": h})  # (B, n)
        sc = hscale(h)[:, None]
        lr_ = ((p1 * hscale(torch.ones_like(h))[:, None] - rew[:, None]) ** 2).mean()
        lsr_n = (hweight(h)[:, None] * ((ph - tgt / sc) ** 2 if not value_loss else (ph * sc - tgt) ** 2)).mean()
        lsr = ((ph * sc - tgt) ** 2).mean()
        # per-horizon-bucket stats for the reliability horizon: sums of se, t, t^2, count
        se = ((ph * sc - tgt) ** 2).mean(1).detach()
        tg = tgt.mean(1).detach()
        bidx = (h[:, None] > bucket_edges[None, :]).sum(1)
        oh = (bidx[:, None] == torch.arange(n_buckets, device=h.device)[None, :]).float()
        bstats = torch.stack([se @ oh, tg @ oh, (tg * tg) @ oh, oh.sum(0)])  # (4, nb)
        return wr * lr_ + wsr * lsr_n, (lr_, lsr.detach(), rew.var(), tgt.var(), tgt.abs().mean(), bstats)

    grad_all = vmap(grad(loss_single, has_aux=True))
    clip = c0["grad_clip"]
    b1, b2, eps_adam = 0.9, 0.999, c0["adam_eps"]

    def update(params, tp, m_, v_, t, lr, obs, act, rew, rew_n, nobs, done, nlegal, h, hn, gamma, wr, wsr, rf, legal, *msr_extra):
        """One gradient step for all agents: vmapped grads + per-agent Adam (lr is (K,)).
        t is a float tensor (Adam step) so the compiled graph is reused across steps."""
        g, aux = grad_all(params, tp, obs, act, rew, rew_n, nobs, done, nlegal, h, hn, gamma, wr, wsr, rf, legal, *msr_extra)
        bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
        if clip > 0:
            gn = torch.sqrt(sum(x.pow(2).flatten(1).sum(1) for x in g.values()))
            sc = (clip / (gn + 1e-6)).clamp(max=1.0)
        newp, newm, newv = {}, {}, {}
        for k in params:
            gk = g[k]
            shp = (-1,) + (1,) * (gk.dim() - 1)
            if clip > 0:
                gk = gk * sc.view(shp)
            mk = b1 * m_[k] + (1 - b1) * gk
            vk = b2 * v_[k] + (1 - b2) * gk * gk
            newp[k] = params[k] - lr.view(shp) * (mk / bc1) / ((vk / bc2).sqrt() + eps_adam)
            newm[k], newv[k] = mk, vk
        return newp, newm, newv, aux

    if c0["compile"]:
        update = torch.compile(update)
        _q_all = torch.compile(_q_all)

    # ------------------------------------------------------- per-agent hyper tensors
    T = lambda xs: torch.tensor(xs, device=device, dtype=torch.float32)
    lr = T([a["lr"] for a in agents])
    _ld = c0.get("lr_decay") or None

    def lr_factor(step):
        """Linear lr decay (shared across agents); 1.0 when lr_decay is off."""
        if not _ld:
            return 1.0
        s0 = float(_ld.get("start", 0.5)) * c0["total_steps"]
        if step <= s0:
            return 1.0
        f = min(1.0, (step - s0) / max(1.0, c0["total_steps"] - s0))
        return 1.0 - f * (1.0 - float(_ld.get("end_frac", 0.1)))
    gamma = T([a["gamma"] if algo == "dqn" else float(a["regret"].get("gamma", 1.0)) if algo == "regret"
               else float((a.get("dueling") or {}).get("gamma", 1.0)) if algo == "dueling"
               else float((a.get("srq") or {}).get("gamma", 1.0)) if algo == "sr" else 1.0 for a in agents])
    # grounded bias against gamma-discounted sums (as reg_gamma): dueling / sr with gamma < 1, and dqn under no_t (plain dqn unchanged)
    gdisc = (algo in ("dueling", "sr") or (algo == "dqn" and no_t)) and bool((gamma != 1.0).any())
    if algo == "sr" and bool((gamma != 1.0).any()):
        assert c0["n_step"] == 1 and all(0.0 < float(a["srq"].get("gamma", 1.0)) <= 1.0 for a in agents), \
            "srq.gamma < 1: n_step 1 only (the n-step reward sum is undiscounted), gamma in (0, 1]"
    wr = T([0.0 if algo == "dqn" else a["reward_loss_weight"] for a in agents])
    wsr = T([a["sr_loss_weight"] for a in agents])
    for a in agents:
        assert a["regret"]["anchor"] in ("aux", "submin") and a["regret"]["gpos"] in ("none", "softplus"), a["regret"]
    rf = T([[float(a["regret"]["anchor"] == "submin"), float(a["regret"]["gpos"] == "softplus"),
             0.0 if a["regret"]["anchor"] == "submin" else float(a["regret"].get("w_aux", 1.0)),
             float(a["regret"].get("Tb", 0.0) or 0.0)] for a in agents])
    q_all = lambda p, obs, h: _q_all(p, obs, h, rf)
    if algo == "regret":
        assert c0["n_step"] == 1 and c0["head"] == "action_out" and c0["sr_param"] in ("plain", "rate"), "regret: unsupported option"
    if algo == "dueling":
        assert c0["n_step"] == 1 and c0["head"] == "action_out" and c0["sr_param"] in ("plain", "rate") and tkind == "max" \
            and pair_c is None and (c0["head_kwargs"] or {}).get("n_heads", 1) == 1, "dueling: unsupported option"
        assert all(0.0 < float((a.get("dueling") or {}).get("gamma", 1.0)) <= 1.0 for a in agents), "dueling.gamma must be in (0, 1]"
    if no_t:  # h = 1 everywhere: the h = 1 reward loss would regress the full value Q(s, a) onto r, the h-dependent options do nothing
        assert algo in ("regret", "dqn") and not msr_on and pair_c is None and c0["sr_param"] == "plain" and float(c0["h_weight_pow"] or 0) == 0.0 \
            and (algo == "dqn" or all(float(a["reward_loss_weight"]) == 0.0 for a in agents)), "no_t: regret / dqn only, no msr / pair_c / rate / h-weights / reward loss"
    if msr_on:
        assert algo == "regret" and msr_mode in ("target", "train", "train_nostop") and msr_kd in ("fixed", "uniform", "geom"), msr
        assert msr_K >= 1 and msr_L >= msr_K and pair_c is None and all(float(a["regret"].get("Tb", 0.0) or 0.0) == 0.0 for a in agents), \
            "msr: needs K <= window, no pair_c, Tb = 0"
        assert c0["buffer_capacity"] % N == 0, "msr: env streams step by N through the buffer"
        assert msr_ks in ("truncate", "clip"), msr
        assert not (msr_auxp and msr_mode == "target" and c0["target"] != "online"), \
            "msr.aux_path in mode target reuses the path pass for the target (needs target: online)"
    assert msr_lg in ("raw", "optzero", "submin", "clamp") and (msr_lg == "raw" or msr_mode == "target"), \
        "msr.label_g: raw | optzero | submin | clamp; optzero / submin / clamp only with msr.mode target"
    assert all(0.0 < float(a["regret"].get("gamma", 1.0)) <= 1.0 for a in agents), "regret.gamma must be in (0, 1]"
    assert not any(float(a["regret"].get("gamma", 1.0)) < 1.0 and float(a["regret"].get("Tb", 0.0) or 0.0) > 0.0 for a in agents), \
        "regret.gamma < 1 with Tb > 0 (r + gamma (V - G)) is not specified"
    curr = VCurriculum([a["curriculum"] for a in agents], Hs, device,
                       total_updates=(c0["total_steps"] - c0["warmup_steps"]) * c0["replay_ratio"])
    curr.set_grid(torch.tensor(c0["horizon_grid"], device=device))
    m_ = {k: torch.zeros_like(v) for k, v in params.items()}
    v_ = {k: torch.zeros_like(v) for k, v in params.items()}
    adam_t = 0

    def policy_params(step):
        betas, epss = [], []
        for a in agents:
            p = a["policy"]
            kind = p.get("kind", "softmax")
            betas.append(0.0 if kind == "greedy" else schedule(p.get("beta", 0.0), step, a["total_steps"], a["warmup_steps"]))
            epss.append(schedule(p.get("eps", 0.0), step, a["total_steps"], a["warmup_steps"]))
        return betas, epss

    def policy_horizon():
        ph = [a["policy_horizon"] for a in agents]
        if all(x is None for x in ph):
            return curr.hmax.float()
        return torch.where(T([x or 0 for x in ph]) > 0, T([x or 0 for x in ph]), curr.hmax.float())

    # acting-horizon randomisation: policy.act_horizon = fixed | episode | step.
    # 'episode'/'step' draw the acting horizon log-uniformly in [act_hmin, policy horizon].
    ah_mode = [a["policy"].get("act_horizon", "fixed") for a in agents]
    ah_min = T([a["policy"].get("act_hmin", 1) for a in agents])[:, None]
    ah_ep = torch.tensor([m == "episode" for m in ah_mode], device=device)[:, None]
    ah_step = torch.tensor([m == "step" for m in ah_mode], device=device)[:, None]
    ah_any = any(m != "fixed" for m in ah_mode)
    act_u = torch.rand(K, N, device=device)  # per-env uniform, fixed within an episode
    # 'bandit': eps-greedy bandit over a horizon grid, one arm per episode, value = EMA of episode
    # return. Eval uses the best arm.
    ah_bandit = torch.tensor([m == "bandit" for m in ah_mode], device=device)[:, None]
    bandit_on = bool(ah_bandit.any())
    if bandit_on:
        arms = T(agents[0]["policy"].get("arms", [10, 25, 50, 100, 200, 500]))
        M = len(arms)
        arm_eps = agents[0]["policy"].get("arm_eps", 0.2)
        arm_alpha = agents[0]["policy"].get("arm_alpha", 0.05)
        arm_val = torch.zeros(K, M, device=device)
        arm_cnt = torch.zeros(K, M, device=device)
        cur_arm = torch.randint(0, M, (K, N), device=device)

    # 'concurrent': the N envs of an agent act at three adjacent levels of a grid (current level and its
    # neighbours, N/3 envs each, assignment rotated every window); every `window` env steps the arms' reward rates over that same window
    # are compared and the current level moves one step toward the best arm if it beats the centre by > tol (relative). Training is
    # unaffected (h ~ [1, max_history]); eval acts at the current level.
    conc_on = any(m == "concurrent" for m in ah_mode)
    if conc_on:
        assert all(m == "concurrent" for m in ah_mode) and N % 3 == 0, "concurrent: all agents, num_envs a multiple of 3"
        cp = dict(levels=[25, 50, 100, 200, 500], start=2, window=30000, tol=0.0)
        cp.update(agents[0]["policy"].get("conc") or {})
        conc_levels = T(cp["levels"])
        conc_L = len(cp["levels"])
        conc_cur = torch.full((K,), int(cp["start"]), device=device, dtype=torch.long)
        conc_rot = 0
        conc_rew = torch.zeros(K, 3, device=device)
        conc_cnt = torch.zeros(K, 3, device=device)
        conc_next = int(cp["window"])
        # gate (competence-gated concurrent controller): an arm may act at a level only if that level is
        # grounded: rel(level) < gate.lo from the latest grounded-bias check (NaN = not measurable = not grounded). An ungrounded +1 arm
        # acts at the current level instead (so it cannot win), and the current level drops one step if rel(cur) > gate.hi.
        conc_gate = cp.get("gate")
        if conc_gate:
            gl = list(c0["horizon_grid"])
            assert all(l in gl for l in cp["levels"]), "concurrent gate: conc levels must be on horizon_grid"
            conc_gidx = T([gl.index(l) for l in cp["levels"]]).long()
            conc_ok = torch.zeros(K, conc_L, dtype=torch.bool, device=device)
            conc_ok[:, 0] = True  # the shortest level is always allowed (nowhere lower to go)

    def conc_arm():  # (N,) arm index 0/1/2 = offset -1/0/+1
        return (torch.arange(N, device=device) + conc_rot) % 3

    def best_arm_h():
        sc = torch.where(arm_cnt > 0, arm_val, torch.full_like(arm_val, -1e9))
        return arms[sc.argmax(1)]

    def choose_arms():
        sc = torch.where(arm_cnt > 0, arm_val, torch.full_like(arm_val, 1e9))  # untried arms first
        greedy = sc.argmax(1)[:, None].expand(K, N)
        rnd = torch.rand(K, N, device=device) < arm_eps
        return torch.where(rnd, torch.randint(0, M, (K, N), device=device), greedy)

    def acting_horizon():
        hp = policy_horizon()[:, None].expand(K, N)
        if conc_on:
            idx = (conc_cur[:, None] + conc_arm()[None, :] - 1).clamp(0, conc_L - 1)
            if conc_gate:
                idx = torch.where(conc_ok.gather(1, idx), idx, conc_cur[:, None].expand_as(idx))
            return conc_levels[idx]
        if not ah_any:
            return hp
        u = torch.where(ah_step, torch.rand(K, N, device=device), act_u)
        hr = torch.exp(torch.log(ah_min) + u * (torch.log(hp) - torch.log(ah_min))).round()
        out = torch.where(ah_ep | ah_step, hr, hp)
        if bandit_on:
            out = torch.where(ah_bandit, arms[cur_arm], out)
        if rel.on:
            out = torch.where(rel.mask[:, None], rel.horizon()[:, None].expand(K, N), out)
        return out

    rel = Reliability(agents, ah_mode, grid, device)

    def eval_horizon():
        if conc_on:
            return conc_levels[conc_cur]
        out = policy_horizon()
        if bandit_on:
            out = torch.where(ah_bandit[:, 0], best_arm_h(), out)
        if rel.on:
            out = torch.where(rel.mask, rel.horizon(), out)
        return out

    # softmax temperature scale: none | std (Q / std over legal actions: scale-free) | h (Q / acting horizon:
    # value per step; for regret = regret per step)
    sm_scale = T([{"none": 0, "std": 1, "h": 2}[a["policy"].get("scale", "none")] for a in agents])[:, None, None]

    # SAC-style automatic temperature: policy.kind=auto. One log-beta per agent, Adam on
    # L = log_beta * (H_norm - H_target), H_norm = entropy / log|legal| measured on the current env states (acting only;
    # Q gets no entropy bonus). policy: {kind: auto, ent: <schedule of the target fraction>, beta0, beta_lr}.
    auto_m = T([float(a["policy"].get("kind") == "auto") for a in agents]) > 0
    auto_any = bool(auto_m.any())
    log_beta = T([math.log(float(a["policy"].get("beta0", 1.0))) for a in agents])
    lb_m, lb_v, lb_t = torch.zeros_like(log_beta), torch.zeros_like(log_beta), [0]
    beta_lr = T([float(a["policy"].get("beta_lr", 0.01)) for a in agents])
    ent_ema = {"hn": torch.zeros(K, device=device), "tgt": torch.zeros(K, device=device), "abserr": torch.zeros(K, device=device)}

    def ent_target(step):
        return T([float(schedule(a["policy"].get("ent", 0.0), step, a["total_steps"], a["warmup_steps"]))
                  if a["policy"].get("kind") == "auto" else 0.0 for a in agents])

    def act(q, betas, epss, legal, ph=None, step=None):  # q (K,N,A), legal (K,N,A) bool, ph (K,N) acting horizon
        if ph is not None and bool((sm_scale > 0).any()):
            qm = q.masked_fill(~legal, 0.0)
            nl = legal.float().sum(-1, keepdim=True).clamp_min(1)
            mu = qm.sum(-1, keepdim=True) / nl
            sd = (((qm - mu) * legal.float()) ** 2).sum(-1, keepdim=True).div(nl).sqrt().clamp_min(1e-6)
            div = torch.where(sm_scale == 1, sd, torch.where(sm_scale == 2, ph[..., None].float(), torch.ones_like(sd)))
            q = q / div
        q = q.masked_fill(~legal, -1e9)
        b = T(betas)[:, None, None]
        if auto_any:
            b = torch.where(auto_m[:, None, None], log_beta.exp()[:, None, None], b)
        greedy = q.argmax(-1)
        logits = q * (math.log(2) / b.clamp_min(1e-8))
        logits = logits - logits.max(-1, keepdim=True).values
        probs = torch.softmax(logits, -1)
        samp = torch.multinomial(probs.reshape(K * N, A), 1).view(K, N)
        if auto_any and step is not None:
            nl = legal.float().sum(-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
            hn = torch.where(nl > 1, ent / nl.clamp_min(2).log(), torch.full_like(ent, float("nan")))
            hk = torch.nanmean(hn, 1)
            ok = auto_m & ~torch.isnan(hk)
            tgt = ent_target(step)
            gk = torch.where(ok, hk - tgt, torch.zeros_like(hk))
            lb_t[0] += 1
            lb_m.mul_(0.9).add_(0.1 * gk)
            lb_v.mul_(0.999).add_(0.001 * gk * gk)
            mh = lb_m / (1 - 0.9 ** lb_t[0])
            vh = lb_v / (1 - 0.999 ** lb_t[0])
            log_beta.sub_(torch.where(ok, beta_lr * mh / (vh.sqrt() + 1e-8), torch.zeros_like(mh))).clamp_(-20.0, 10.0)
            hk0 = torch.nan_to_num(hk, 0.0)
            ent_ema["hn"].mul_(0.99).add_(0.01 * hk0)
            ent_ema["tgt"].copy_(tgt)
            ent_ema["abserr"].mul_(0.99).add_(0.01 * gk.abs())
        a = torch.where(b[..., 0] > 0, samp, greedy)
        e = T(epss)[:, None]
        rnd = torch.rand(K, N, device=device) < e
        return torch.where(rnd, random_legal(legal), a)

    def random_legal(legal):
        return torch.multinomial(legal.float().reshape(-1, A), 1).view(legal.shape[:-1])

    # ------------------------------------------------------- buffer (K, cap, ...)
    cap = c0["buffer_capacity"]
    bobs = torch.zeros((K, cap, *env.obs_shape), dtype=getattr(env, "obs_dtype", torch.bool), device=device)
    bnobs = torch.zeros_like(bobs)
    bact = torch.zeros((K, cap), dtype=torch.long, device=device)
    brew = torch.zeros((K, cap), device=device)
    bdone = torch.zeros((K, cap), device=device)
    bnlegal = torch.ones((K, cap, A), dtype=torch.bool, device=device)
    blegal = torch.ones((K, cap, A), dtype=torch.bool, device=device)  # legal actions at s (regret: argmin over legal)
    btrunc = torch.zeros((K, cap), device=device)  # time-limit ends (for the grounded check only)
    ptr, size = 0, 0
    kidx = torch.arange(K, device=device)[:, None]

    # ------------------------------------------------------- logging (none | chronist)
    logger = {"chronist": ChronistLogger}.get(c0.get("logger", "none"), NullLogger)(agents, cfg, c0)

    # ------------------------------------------------------- loop
    obs = env.reset().view(K, N, *env.obs_shape)
    ep_ret = torch.zeros(K, N, device=device)
    cum_rew = torch.zeros(K, device=device)  # cumulative reward per agent (per env), for the grounded controller's probation
    ep_len = torch.zeros(K, N, device=device)
    win = dict(ret=torch.zeros(K, device=device), cnt=torch.zeros(K, device=device),
               len=torch.zeros(K, device=device), max=torch.full((K,), -1e9, device=device))
    acc = dict(lr=torch.zeros(K, device=device), lsr=torch.zeros(K, device=device),
               tabs=torch.zeros(K, device=device), n=0, k=torch.zeros(K, device=device))
    hist = [dict(step=[], train_return=[], eval_step=[], eval_return=[], eval_return_std=[], eval_length=[],
                 hmax=[], loss_r=[], loss_sr=[], nmse=[]) for _ in range(K)]
    all_ret_sum = torch.zeros(K, device=device)
    all_cnt = torch.zeros(K, device=device)
    best_eval = [-float("inf")] * K   # save_model: per-agent best-eval snapshot (CPU copy of that agent's params)
    best_snap = [None] * K
    max_ret = torch.full((K,), -1e9, device=device)
    B = c0["batch_size"]
    total, warm = c0["total_steps"], c0["warmup_steps"]
    n_iters = total // N
    next_log, next_eval = c0["log_every"], c0["eval_every"]
    grad_credit = 0.0
    t0 = time.time()
    ground_every = c0["ground_every"] or (2000 if (curr.on and curr.kind == "grounded") or (conc_on and conc_gate) else 0)
    next_ground = 0
    last_ground = None
    ggrid = torch.tensor(c0["horizon_grid"], device=device)

    @torch.no_grad()
    def grounded_bias(size, ptr, M=256):
        """Bias of SR(s,a,h) against the realised h-step reward sums in the replay buffer
        (per env stream: with N envs the buffer interleaves them, so a window steps by N; episodes cut at dones). Returns (bias, rel) of shape (K, G),
        rel = mean(pred - mc) / (mean|mc| + 1); NaN for grid horizons longer than the buffer."""
        G = len(ggrid)
        hmax_g = int(ggrid.max())
        valid = ggrid < size
        L = min(hmax_g, (size - 1) // N)
        if L < 2:
            return torch.full((K, G), float("nan"), device=device), torch.full((K, G), float("nan"), device=device)
        recent = c0["ground_recent"]  # only use windows that start in the most recent transitions (near on-policy)
        hi_o = size if not recent else min(size, L * N + int(recent))
        o = torch.randint(L * N, hi_o + 1, (K, M), device=device)  # window start o transitions back; its last step is o - (L-1)N >= N
        i = (ptr - o) % cap
        idx = (i[..., None] + N * torch.arange(L, device=device)) % cap  # (K, M, L), same env stream
        R = brew[kidx[..., None], idx]
        D = bdone[kidx[..., None], idx]
        TR = btrunc[kidx[..., None], idx]
        alive = torch.cat([torch.ones_like(D[..., :1]), torch.cumprod(1 - D, -1)[..., :-1]], -1)
        if reg_gamma or gdisc:  # discounted: the regret values estimate the gamma-discounted h-step sum
            mc = (R * alive * gamma[:, None, None] ** torch.arange(L, device=device, dtype=R.dtype)).cumsum(-1)
        else:
            mc = (R * alive).cumsum(-1)
        # a window that hits a time-limit truncation (before any termination) within h steps has no valid
        # h-step sum: the episode was cut, so exclude it for that h. trunc_by[..., j] = truncated within steps 0..j
        trunc_by = (torch.cumsum(TR * alive, -1) > 0).float()
        ob = bobs[kidx, i].float()
        ac = bact[kidx, i]
        bias = torch.full((K, G), float("nan"), device=device)
        rel = torch.full((K, G), float("nan"), device=device)
        for g in range(G):
            hg = int(ggrid[g])
            if hg > L:
                continue
            hfull = torch.full((K, M), float(hg), device=device)
            if algo == "dueling":  # mean over the legal actions of s (as in the loss)
                pred = _q_all_legal(params, ob, hfull, blegal[kidx, i]).gather(2, ac[..., None]).squeeze(2)
            else:
                pred = q_all(params, ob, hfull).gather(2, ac[..., None]).squeeze(2)
            m = mc[..., hg - 1]
            w = 1.0 - (trunc_by[..., hg - 2] if hg >= 2 else torch.zeros_like(m))  # valid windows
            nw = w.sum(1)
            b = ((pred - m) * w).sum(1) / nw.clamp_min(1)
            r = b / ((m.abs() * w).sum(1) / nw.clamp_min(1) + 1.0)
            ok = nw >= 16
            bias[:, g] = torch.where(ok, b, torch.full_like(b, float("nan")))
            rel[:, g] = torch.where(ok, r, torch.full_like(r, float("nan")))
        return bias, rel

    shift = c0["shift"] or {}

    def reward_scale_at(step):
        """Distribution-shift test: rewards are multiplied by shift.reward_scale from shift.step on."""
        base_scale = float(c0["reward_scale"])
        if shift and step >= shift["step"]:
            return base_scale * float(shift.get("reward_scale", 1.0))
        return base_scale

    perm_t = torch.tensor(shift.get("action_perm") or list(range(A)), device=device)

    print(f"K={K} agents, {n_params} params each, N={N} envs each, {n_iters} iterations", flush=True)

    for it in range(n_iters):
        step = it * N
        legal_now = env.legal.view(K, N, A)
        if step < warm:
            action = random_legal(legal_now)
        else:
            ph = acting_horizon()
            with torch.no_grad():
                q = q_all(params, obs.float(), ph)
            action = act(q, *policy_params(step), legal_now, ph, step=step)
        env_action = action
        if shift.get("action_perm") and step >= shift["step"]:
            env_action = perm_t[action]
        nobs, rew, term, trunc, obs_after = env.step(env_action.reshape(-1))
        nobs = nobs.view(K, N, *env.obs_shape)
        rew, term, trunc = rew.view(K, N), term.view(K, N), trunc.view(K, N)
        rscale = reward_scale_at(step)
        if rscale != 1.0:
            rew = rew * rscale
        if conc_on and step >= warm:
            oh = (conc_arm()[:, None] == torch.arange(3, device=device)[None, :]).float()  # (N, 3)
            conc_rew += rew @ oh
            conc_cnt += oh.sum(0)[None, :]
            if step + N >= conc_next:
                conc_next += int(cp["window"])
                rate = conc_rew / conc_cnt.clamp_min(1)
                valid = torch.stack([conc_cur > 0, torch.ones_like(conc_cur, dtype=torch.bool), conc_cur < conc_L - 1], 1)
                if conc_gate:  # an ungrounded +1 arm acted at the current level: it carries no information about the level above
                    valid[:, 2] &= conc_ok.gather(1, (conc_cur + 1).clamp(max=conc_L - 1)[:, None]).squeeze(1)
                rate_v = rate.masked_fill(~valid, -1e9)
                best = rate_v.argmax(1)
                better = rate_v.gather(1, best[:, None]).squeeze(1) > rate[:, 1] + cp["tol"] * rate[:, 1].abs()
                conc_cur = torch.where(better & (best != 1), (conc_cur + best - 1).clamp(0, conc_L - 1), conc_cur)
                conc_rew.zero_(); conc_cnt.zero_()
                conc_rot += 1
        idx = (torch.arange(N, device=device) + ptr) % cap
        bobs[:, idx] = obs
        bnobs[:, idx] = nobs
        bact[:, idx] = action
        brew[:, idx] = rew
        bdone[:, idx] = term.float()
        bnlegal[:, idx] = env.next_legal.view(K, N, A)
        blegal[:, idx] = legal_now
        btrunc[:, idx] = trunc.float()
        ptr = (ptr + N) % cap
        size = min(size + N, cap)
        ep_ret += rew
        cum_rew += rew.sum(1) / N
        ep_len += 1
        end = (term | trunc).float()
        win["ret"] += (ep_ret * end).sum(1)
        win["len"] += (ep_len * end).sum(1)
        win["cnt"] += end.sum(1)
        win["max"] = torch.maximum(win["max"], torch.where(end > 0, ep_ret, -1e9).max(1).values)
        if bandit_on:
            oh = torch.nn.functional.one_hot(cur_arm, M).float() * end[..., None]  # (K, N, M)
            hit = oh.sum(1)
            mean_ret = (oh * ep_ret[..., None]).sum(1) / hit.clamp_min(1)
            first = (arm_cnt == 0) & (hit > 0)
            arm_val = torch.where(first, mean_ret, torch.where(hit > 0, arm_val + arm_alpha * (mean_ret - arm_val), arm_val))
            arm_cnt = arm_cnt + hit
            cur_arm = torch.where(end > 0, choose_arms(), cur_arm)
        ep_ret *= 1 - end
        if ah_any:
            act_u = torch.where(end > 0, torch.rand(K, N, device=device), act_u)
        ep_len *= 1 - end
        obs = obs_after.view(K, N, *env.obs_shape)
        step += N

        # ---------------------------------------------------- learn
        if step > warm:
            grad_credit += N * c0["replay_ratio"]
            while grad_credit >= 1.0:
                grad_credit -= 1.0
                nstep = c0["n_step"]
                if nstep > 1 and algo != "dqn":  # windows i..i+n-1 must already be written
                    bi = (ptr - torch.randint(nstep, size + 1, (K, B), device=device)) % cap
                elif c0["sample_without_replacement"]:  # as in the original ReplayBuffer
                    bi = torch.rand(K, size, device=device).argsort(1)[:, :B]
                else:
                    bi = torch.randint(0, size, (K, B), device=device)
                b_obs = bobs[kidx, bi].float()
                b_nobs = bnobs[kidx, bi].float()
                b_act, b_rew, b_done = bact[kidx, bi], brew[kidx, bi], bdone[kidx, bi]
                b_nlegal = bnlegal[kidx, bi]
                b_legal = blegal[kidx, bi]
                if algo == "dqn" or no_t:  # no_t: h' = h = 1 > 0, the target bootstraps up to the episode end
                    h = torch.ones(K, B, device=device)
                    hn = h
                else:
                    hm = curr.hmax.clamp_min(2).float()[:, None]
                    if c0["horizon_sampling"] == "loguniform1":  # [1, H]: no separate base case needed (h=0 convention)
                        u = torch.rand(K, B, device=device)
                        h = torch.exp(u * torch.log(hm + 1)).floor().clamp(1, None)
                        h = torch.minimum(h, hm)
                    elif c0["horizon_sampling"] == "triangular1":  # p(k) ~ hm - k + 1 on [1, hm]
                        u = torch.rand(K, B, device=device)
                        h = torch.ceil(hm * (1.0 - torch.sqrt(u))).clamp(1, None)
                        h = torch.minimum(h, hm)
                    elif c0["horizon_sampling"] == "uniform1":
                        h = 1 + (torch.rand(K, B, device=device) * hm).floor()
                        h = torch.minimum(h, hm)
                    elif c0["horizon_sampling"] == "loguniform":
                        u = torch.rand(K, B, device=device)
                        h = torch.exp(math.log(2) + u * (torch.log(hm + 1) - math.log(2))).floor()
                    else:
                        h = 2 + (torch.rand(K, B, device=device) * (hm - 1)).floor()
                    if not c0["horizon_sampling"].endswith("1"):
                        h = torch.minimum(h.clamp_min(2), hm)
                    hn = h - 1
                b_rew_n = b_rew
                if nstep > 1 and algo != "dqn":
                    # n-step SR target: sum of the next k = min(n, h) rewards (cut at episode ends), then bootstrap
                    # from the state after the last summed step with horizon h - k (no bootstrap if h - k = 0 or
                    # a termination was hit). For h <= n this is a pure Monte-Carlo sum.
                    J = torch.arange(nstep, device=device)
                    idxw = (bi[..., None] + J) % cap
                    Rw = brew[kidx[..., None], idxw]
                    endw = ((bdone[kidx[..., None], idxw] + btrunc[kidx[..., None], idxw]) > 0).float()
                    within = (J.float()[None, None, :] < torch.minimum(h, torch.full_like(h, nstep))[..., None]).float()
                    ein = endw * within
                    alive = torch.cat([torch.ones_like(ein[..., :1]), torch.cumprod(1 - ein, -1)[..., :-1]], -1)
                    use = within * alive
                    b_rew_n = (Rw * use).sum(-1)
                    kst = use.sum(-1)
                    last = (bi + kst.long() - 1) % cap
                    b_nobs = bnobs[kidx, last].float()
                    b_nlegal = bnlegal[kidx, last]
                    hn = h - kst
                    b_done = torch.clamp(bdone[kidx, last] + (hn <= 0).float(), max=1.0)
                msr_extra = ()
                if msr_on:  # multi-step regret: path s_0..s_k along the same env stream (stride N), k per sample
                    u = None if msr_kd == "fixed" else torch.rand(K, B, device=device)  # same random stream as before
                    kk, last, b_rew_n, idxw = msr_window(bi, u, h, ptr, cap, N, msr_L, brew, bdone, btrunc, msr_kd, msr_K, msr_ks,
                                                         gamma if reg_gamma else None)
                    b_nobs = bnobs[kidx, last].float()
                    b_nlegal = bnlegal[kidx, last]
                    b_done = bdone[kidx, last]  # termination: no bootstrap; truncation: bootstrap from the stored next obs (as the base)
                    hn = h - kk
                    mi = idxw[..., 1:].permute(0, 2, 1).reshape(K, -1)  # (K, (L-1)*B), offset-major
                    msr_extra = (bobs[kidx, mi].float(), bact[kidx, mi], blegal[kidx, mi], kk)
                    acc["k"] += kk.mean(1)
                if pair_c is not None:  # second horizon per transition (same transition, independent log-uniform draw)
                    assert algo == "regret" and c0["horizon_sampling"] == "loguniform1" and nstep == 1
                    u2 = torch.rand(K, B, device=device)
                    h2 = torch.minimum(torch.exp(u2 * torch.log(hm + 1)).floor().clamp(1, None), hm)
                    cat = lambda x: torch.cat([x, x], 1)
                    b_obs, b_act, b_rew, b_rew_n, b_nobs, b_done, b_nlegal, b_legal = map(
                        cat, (b_obs, b_act, b_rew, b_rew_n, b_nobs, b_done, b_nlegal, b_legal))
                    h = torch.cat([h, h2], 1)
                    hn = h - 1
                wsr_eff = wsr if algo == "dqn" else wsr * (curr.hmax >= 2).float()
                adam_t += 1
                tp = tparams if tparams is not None else params
                params, m_, v_, (l_r, l_sr, v_r, v_sr, t_abs, bst) = update(
                    params, tp, m_, v_, torch.tensor(float(adam_t), device=device), lr * lr_factor(step),
                    b_obs, b_act, b_rew, b_rew_n, b_nobs, b_done, b_nlegal, h, hn, gamma, wr, wsr_eff, rf, b_legal, *msr_extra)
                if tparams is not None:
                    if c0["target"] == "polyak":
                        for k in params:
                            tparams[k].lerp_(params[k], c0["polyak_tau"])
                    elif adam_t % c0["target_period"] == 0:
                        for k in params:
                            tparams[k].copy_(params[k])
                curr.update(l_r, l_sr, v_r, v_sr)
                rel.update(bst)
                acc["lr"] += l_r
                acc["lsr"] += l_sr
                acc["tabs"] += t_abs
                acc["n"] += 1

        # ---------------------------------------------------- log
        if ground_every and step > warm and step >= next_ground:
            next_ground += ground_every
            gb, grel = grounded_bias(size, ptr)
            last_ground = (gb, grel)
            curr.ground_update(grel, step, cum_rew)
            if conc_on and conc_gate:
                cr = grel[:, conc_gidx]  # (K, conc_L)
                conc_ok = torch.nan_to_num(cr, nan=1e9) < conc_gate.get("lo", 0.5)
                conc_ok[:, 0] = True
                drop = (conc_cur > 0) & (torch.nan_to_num(cr.gather(1, conc_cur[:, None]).squeeze(1), nan=0.0) > conc_gate.get("hi", 1.0))
                conc_cur = torch.where(drop, conc_cur - 1, conc_cur)

        if step >= next_log:
            next_log += c0["log_every"]
            n = max(acc["n"], 1)
            L_r = (acc["lr"] / n).tolist()
            L_sr = (acc["lsr"] / n).tolist()
            T_abs = (acc["tabs"] / n).tolist()
            K_mean = (acc["k"] / n).tolist()
            acc = dict(lr=torch.zeros(K, device=device), lsr=torch.zeros(K, device=device),
               tabs=torch.zeros(K, device=device), n=0, k=torch.zeros(K, device=device))
            cnt = win["cnt"].tolist()
            rets = (win["ret"] / win["cnt"].clamp_min(1)).tolist()
            lens = (win["len"] / win["cnt"].clamp_min(1)).tolist()
            all_ret_sum += win["ret"]
            all_cnt += win["cnt"]
            max_ret = torch.maximum(max_ret, win["max"])
            for kk in ("ret", "cnt", "len"):
                win[kk].zero_()
            win["max"].fill_(-1e9)
            hm = curr.hmax.tolist()
            if rel.on:
                rh = rel.horizon().tolist()
                rn = rel.nmse().tolist()
                for i in range(K):
                    if rel.mask[i]:
                        hist[i].setdefault("rel_h", []).append((step, rh[i]))
                        hist[i].setdefault("rel_nmse", []).append((step, rn[i]))
                        logger.add(i, {"reliable/h": rh[i], **{f"reliable/nmse_b{g}": x for g, x in zip(grid, rn[i])}})
                print("  rel H " + ",".join(str(int(x)) for x, mk in zip(rh, rel.mask.tolist()) if mk)
                      + " | nmse(agent0) " + " ".join(f"{x:.2f}" for x in rn[0]), flush=True)
            if algo == "regret" and size > B:
                with torch.no_grad():
                    di = torch.randint(0, size, (K, 512), device=device)
                    dob, dac = bobs[kidx[:, :1].expand(-1, 512), di].float(), bact[kidx[:, :1].expand(-1, 512), di]
                    for hd in (50.0, float(max(Hs))):
                        dg = regret_diag(params, dob, dac, torch.full((K, 512), hd, device=device), rf).tolist()
                        for i in range(K):
                            hist[i].setdefault(f"regret_diag_h{int(hd)}", []).append((step, dg[i]))
                            logger.add(i, {f"regret/h{int(hd)}_{n_}": x for n_, x in zip(("min_g", "g_act", "p_greedy_act", "mean_g"), dg[i])})
                    print(f"  regret diag h{int(hd)} (agent0) min_g {dg[0][0]:+.3f} g_act {dg[0][1]:+.3f} "
                          f"P(act=argmin) {dg[0][2]:.2f} mean_g {dg[0][3]:+.3f}", flush=True)
            if last_ground is not None:
                gb, grel = (x.tolist() for x in last_ground)
                for i in range(K):
                    hist[i].setdefault("ground_rel", []).append((step, grel[i]))
                    logger.add(i, {f"grounded/rel_bias_h{int(g)}": x for g, x in zip(ggrid.tolist(), grel[i]) if x == x})
                print("  grounded rel bias (agent0) " + " ".join(
                    f"h{int(g)}:{x:+.2f}" for g, x in zip(ggrid.tolist(), grel[0]) if x == x), flush=True)
            bh = [x if ab else None for x, ab in zip(best_arm_h().tolist(), ah_bandit[:, 0].tolist())] \
                if bandit_on else [None] * K
            nm = curr.nmse().tolist() if curr.nmse() is not None else [None] * K
            betas, epss = policy_params(step)
            sps = step * K / (time.time() - t0)
            for i in range(K):
                hst = hist[i]
                hst["hmax"].append((step, hm[i]))
                if conc_on:
                    hst.setdefault("act_h", []).append((step, float(conc_levels[conc_cur[i]])))
                hst["loss_r"].append((step, L_r[i]))
                hst["loss_sr"].append((step, L_sr[i]))
                if nm[i] is not None:
                    hst["nmse"].append((step, nm[i]))
                hst.setdefault("target_abs", []).append((step, T_abs[i]))
                if auto_any and bool(auto_m[i]):
                    ab = [float(log_beta[i].exp()), float(ent_ema["hn"][i]), float(ent_ema["tgt"][i]), float(ent_ema["abserr"][i])]
                    hst.setdefault("auto_beta", []).append((step, ab))  # [beta, H_norm EMA, H_target, |H_norm - H_target| EMA]
                    betas[i] = ab[0]
                m = {"loss/reward": L_r[i], "loss/sr": L_sr[i], "sr/target_abs_mean": T_abs[i], "curriculum/hmax": hm[i], "curriculum/reverts": int(curr.n_revert[i]) if hasattr(curr, "n_revert") else 0,
                     "policy/beta": betas[i], "policy/eps": epss[i], "sps_total": sps}
                if nm[i] is not None:
                    m["curriculum/nmse"] = nm[i]
                if msr_on:
                    m["msr/mean_k"] = K_mean[i]
                    hst.setdefault("msr_mean_k", []).append((step, K_mean[i]))
                if bh[i] is not None:
                    m["bandit/best_h"] = bh[i]
                    hst.setdefault("best_h", []).append((step, bh[i]))
                if cnt[i] > 0:
                    hst["step"].append(step)
                    hst["train_return"].append(rets[i])
                    m.update({"episode/return": rets[i], "episode/length": lens[i], "episode/count": cnt[i]})
                logger.add(i, m)
            logger.flush(step)
            if auto_any:
                print("  auto-beta (agent beta / H_norm / target / |err|): " + "  ".join(
                    f"{float(log_beta[i].exp()):.3g}/{float(ent_ema['hn'][i]):.2f}/{float(ent_ema['tgt'][i]):.2f}/{float(ent_ema['abserr'][i]):.2f}"
                    for i in range(K) if bool(auto_m[i])), flush=True)
            mr = [r for r, c in zip(rets, cnt) if c > 0]
            print(f"step {step} | ret mean {np.mean(mr) if mr else float('nan'):.2f} max {max(mr) if mr else float('nan'):.2f}"
                  f" | lr {np.mean(L_r):.4f} lsr {np.mean(L_sr):.4f} | |tgt| {np.mean(T_abs):.2f} | H {np.mean(hm):.0f}{(' bestH ' + ','.join(str(int(x)) for x in bh if x is not None)) if bandit_on else ''} | sps(total) {sps:.0f}",
                  flush=True)

        if step >= next_eval or it == n_iters - 1:
            next_eval += c0["eval_every"]
            er, es, el = evaluate(q_all, params, c0, K, eval_horizon(), device, cfg["seed"] * 1000 + step,
                                  reward_scale_at(step),
                                  perm_t if (shift.get("action_perm") and step >= shift["step"]) else None)
            for i in range(K):
                hist[i]["eval_step"].append(step)
                hist[i]["eval_return"].append(er[i])
                hist[i]["eval_return_std"].append(es[i])
                hist[i]["eval_length"].append(el[i])
                logger.add(i, {"eval/return": er[i], "eval/return_std": es[i], "eval/length": el[i]})
            if c0["save_model"]:
                for i in range(K):
                    if er[i] > best_eval[i]:
                        best_eval[i] = er[i]
                        best_snap[i] = dict(step=step, eval_return=er[i],
                                            state_dict={k: v[i].detach().cpu().clone() for k, v in params.items()})
            logger.flush(step)
            print(f"EVAL step {step} | mean {np.mean(er):.2f} | per agent {' '.join(f'{x:.1f}' for x in er)}", flush=True)

    # ------------------------------------------------------- summaries
    all_mean = (all_ret_sum / all_cnt.clamp_min(1)).tolist()
    max_ret = max_ret.tolist()
    summaries = []
    for i, a in enumerate(agents):
        hst = hist[i]
        tr = hst["train_return"]
        ev = hst["eval_return"]
        s = dict(final_eval=ev[-1], max_eval=max(ev), mean_eval=float(np.mean(ev)),
                 last10pct_train_return=float(np.mean(tr[-max(1, len(tr) // 10):])) if tr else None,
                 mean_train_return=all_mean[i], max_train_return=max_ret[i],
                 wall_time=time.time() - t0, n_agents_in_process=K)
        summaries.append(s)
        with open(os.path.join(out_dir, a["name"] + ".json"), "w") as f:
            json.dump(dict(config={k: v for k, v in a.items() if k not in ("grid", "variants")},
                           summary=s, history=hst), f)
        logger.add(i, s)
    logger.finish()
    print("SUMMARY final_eval", [round(s["final_eval"], 2) for s in summaries], flush=True)
    print("SUMMARY mean_eval", [round(s["mean_eval"], 2) for s in summaries], flush=True)
    if c0["save_model"]:
        # One file per agent and kind: {state_dict (loads into SRModel built from config), config, step, eval_return, model_args}.
        mdir = os.path.join(out_dir, "models"); os.makedirs(mdir, exist_ok=True)
        margs = dict(obs_shape=tuple(env.obs_shape), num_actions=A + (1 if c0["algo"] in ("regret", "dueling") else 0), max_history=h_norm,
                     encoder=c0["encoder"], head=c0["head"], dim=c0["embedding_dim"],
                     enc_kwargs=c0["enc_kwargs"], head_kwargs=c0["head_kwargs"])
        for i, a in enumerate(agents):
            acfg = {k: v for k, v in a.items() if k not in ("grid", "variants")}
            ev = hist[i]["eval_return"]
            torch.save(dict(state_dict={k: v[i].detach().cpu().clone() for k, v in params.items()}, config=acfg, model_args=margs,
                            step=total, eval_return=ev[-1] if ev else None), os.path.join(mdir, a["name"] + "_final.pt"))
            if best_snap[i] is not None:
                torch.save(dict(best_snap[i], config=acfg, model_args=margs), os.path.join(mdir, a["name"] + "_best.pt"))
        print(f"saved models to {mdir}", flush=True)
    return summaries


@torch.no_grad()
def evaluate(q_all, params, c0, K, ph, device, seed, rscale=1.0, perm=None):
    E = c0["eval_episodes"]
    env = make_vec_env(c0["env_backend"], c0["env_name"], K * E, seed=seed, max_episode_steps=c0["eval_max_steps"],
                 sticky_action_prob=c0["sticky_action_prob"], **c0["env_kwargs"])
    obs = env.reset().view(K, E, *env.obs_shape)
    ret = torch.zeros(K, E, device=device)
    length = torch.zeros(K, E, device=device)
    done = torch.zeros(K, E, dtype=torch.bool, device=device)
    phh = ph[:, None].expand(K, E)
    for t in range(c0["eval_max_steps"]):
        a = q_all(params, obs.float(), phh).masked_fill(~env.legal.view(K, E, -1), -1e9).argmax(-1)
        if perm is not None:
            a = perm[a]
        _, r, term, trunc, o = env.step(a.reshape(-1))
        r = r * rscale
        ret += r.view(K, E) * (~done)
        length += (~done).float()
        done |= (term | trunc).view(K, E)
        obs = o.view(K, E, *env.obs_shape)
        if t % 50 == 0 and bool(done.all()):
            break
    return ret.mean(1).tolist(), ret.std(1).tolist(), length.mean(1).tolist()


if __name__ == "__main__":
    train(parse_cli(sys.argv[1:], DEFAULTS))
