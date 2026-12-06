"""Overestimation of a trained run (one row x env, every seed) at one snapshot step.
For each seed's snapshot: roll out the network's own policy (greedy at the acting level H, or eps-greedy) in E = 32 parallel episodes
from fresh resets (JAX key = seed index), cap 5000 steps, and record the prediction for the taken action and the realised return:
  horizon rows (algo sr / regret / dueling, gamma 1):  Q(s_t, a_t, h) vs the undiscounted sum of the next h rewards (h = 50, 200 and H)
  discounted horizon rows (regret.gamma 0.99, H 500):  Q(s_t, a_t, H) vs the gamma-discounted H-step sum
  DQN / DDQN (no_t):                                   Q(s_t, a_t) vs the gamma-discounted return to the episode end (level "disc")
Q is the trainer's Q: regret V - g (anchor submin: V - (g - min_legal g)), dueling V + A - mean_legal A, sr / dqn the raw output.
On 2048 the greedy / random actions use the legal-action masks and rewards are multiplied by the run's reward_scale.
Only complete windows count (the episode terminated, or t + h fits before the cap).
Per seed: bias = mean(pred - realised); rel = bias / (mean |realised| + 1). Reported: mean and s.e. over seeds.
usage: python -m rsr.overestimation --run-dir runs/final_breakout_ours --step 5000000 --eps 0 [--out x.json --key ours]
"""
import argparse
import glob
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import minatar_jax  # noqa: E402
from .nets import SRModel  # noqa: E402

PGX2048 = "2048"


def build_sr(cfg, obs_shape, A, sd):
    regret = cfg["algo"] == "regret"
    dueling = cfg["algo"] == "dueling"
    no_t = bool(cfg.get("no_t"))  # the trainer feeds the constant level 1 to every network call
    m = SRModel(obs_shape, A + int(regret or dueling), cfg.get("h_norm") or cfg["max_history"], cfg["encoder"], cfg["head"], cfg["embedding_dim"],
                cfg.get("enc_kwargs"), cfg.get("head_kwargs"))
    m.load_state_dict(sd)
    m.eval()
    submin = regret and (cfg.get("regret") or {}).get("anchor", "aux") == "submin"  # dmax: g - min_legal g (as vtrain regret_split)
    assert not regret or (cfg.get("regret") or {}).get("gpos", "none") == "none", "regret.gpos softplus: not mirrored"

    def q(x, h, legal=None):
        """legal (B, A) bool or None (all legal): the legal mean (dueling) / legal min (submin), as the trainer's losses."""
        out = m.q(x, 1.0 if no_t else float(h))
        if dueling:
            adv = out[:, 1:]
            mu = adv.mean(1, keepdim=True) if legal is None else \
                (adv * legal).sum(1, keepdim=True) / legal.float().sum(1, keepdim=True).clamp_min(1.0)
            return out[:, :1] + adv - mu
        if submin:
            g = out[:, 1:]
            return out[:, :1] - (g - (g if legal is None else g.masked_fill(~legal, 1e9)).min(1, keepdim=True).values)
        return out[:, :1] - out[:, 1:] if regret else out
    return q


_JIT = {}


def make_env(game):
    if game == PGX2048:
        import pgx
        return pgx.make("2048")
    return minatar_jax.make(game)


@torch.no_grad()
def rollout(game, qfn_act, qfn_pred, E=32, cap=5000, seed=0, eps=0.01, rscale=1.0):
    """qfn_pred(x, a) -> dict level -> (E,) predictions; returns (dict level -> (T, E), rews, alive, done).
    2048: greedy and eps-random over the legal actions; rewards times rscale."""
    masked = game == PGX2048
    if game not in _JIT:
        env = make_env(game)
        _JIT[game] = (env, jax.jit(jax.vmap(env.init)), jax.jit(jax.vmap(env.step)))
    env, init, step = _JIT[game]
    key = jax.random.PRNGKey(seed)
    key, k = jax.random.split(key)
    st = init(jax.random.split(k, E))
    rng = np.random.default_rng(seed)
    preds, rews, alive = [], [], []
    done = np.zeros(E, bool)
    for t in range(cap):
        x = torch.as_tensor(np.asarray(st.observation), dtype=torch.float32)
        qa = qfn_act(x)
        if masked:
            lg = np.asarray(st.legal_action_mask)
            lg = np.where(lg.any(1, keepdims=True), lg, True)  # ended episodes (no legal move): any action, its reward is masked
            a = qa.masked_fill(~torch.as_tensor(lg), -float("inf")).argmax(1).numpy()
            u = rng.random(E)
            cum = np.cumsum(lg, 1)  # random legal action: the k-th legal one, k uniform in [0, n_legal)
            ra = (cum <= np.floor(rng.random(E) * cum[:, -1])[:, None]).sum(1)
            a = np.where(u < eps, ra, a)
            preds.append(qfn_pred(x, torch.as_tensor(a), torch.as_tensor(lg)))
        else:
            a = qa.argmax(1).numpy()
            a = np.where(rng.random(E) < eps, rng.integers(0, env.num_actions, E), a)
            preds.append(qfn_pred(x, torch.as_tensor(a)))
        key, k = jax.random.split(key)
        st = step(st, jnp.asarray(a, jnp.int32), jax.random.split(k, E))
        r = np.asarray(st.rewards[:, 0])
        rews.append((r * rscale if rscale != 1.0 else r) * ~done)
        alive.append(~done)
        done = done | np.asarray(st.terminated)
        if done.all():
            break
    return {k: np.stack([p[k] for p in preds]) for k in preds[0]}, np.stack(rews), np.stack(alive), done


def realised(rews, alive, done_final, h=None, gamma=1.0):
    """per (t, e): sum_{j<h} gamma^j r_{t+j} and a validity mask (window complete or the episode ended inside it)."""
    T, E = rews.shape
    out = np.zeros((T, E))
    valid = np.zeros((T, E), bool)
    for e in range(E):
        r = rews[:, e]
        L = int(alive[:, e].sum())  # steps until (and including) the terminal step
        G = np.zeros(L + 1)  # G[t] = sum_{j>=t} gamma^(j-t) r_j within the episode (reverse recursion: numerically stable)
        for t in range(L - 1, -1, -1):
            G[t] = r[t] + gamma * G[t + 1]
        for t in range(L):
            end = L if h is None else min(L, t + h)
            out[t, e] = G[t] - gamma ** (end - t) * G[end]
            # complete if the episode terminated (rewards after the end are 0) or the h-step window fits before the cap
            valid[t, e] = bool(done_final[e]) or (h is not None and t + h <= L)
    return out, valid


def measure(run_dir, step, eps=0.0, levels=(50, 200), key=None):
    """All seeds of one run directory (<run_dir>/*.json for the config, <run_dir>/snaps/*.pt, the snapshot nearest to step).
    Returns {f"{key}:h{level}:step{step}": dict(n, eps, bias, rel, rel_se, bias_se, absreal, per_seed)}; key defaults to the dir name."""
    key = key or os.path.basename(os.path.normpath(run_dir))
    js = sorted(glob.glob(os.path.join(run_dir, "*.json")))
    assert js, f"no run JSON in {run_dir}"
    cfg = json.load(open(js[0]))["config"]
    g = str(cfg["env_name"])  # minatar_fixed:<game> or 2048 (YAML reads 2048 as an int)
    g = g.split(":", 1)[1] if g.startswith("minatar_fixed:") else g
    env = make_env(g)
    obs_shape, A = tuple(env.observation_shape), env.num_actions
    snaps = sorted(glob.glob(os.path.join(run_dir, "snaps", "*.pt")))
    f = min(snaps, key=lambda q: abs(int(os.path.basename(q)[:-3]) - step))
    d = torch.load(f, map_location="cpu")
    K = next(iter(d["params"].values())).shape[0]
    H = int(cfg["max_history"])
    gam = float(cfg.get("regret", {}).get("gamma", 1.0)) if cfg["algo"] == "regret" else \
        float((cfg.get("dueling") or {}).get("gamma", 1.0)) if cfg["algo"] == "dueling" else \
        float((cfg.get("srq") or {}).get("gamma", 1.0)) if cfg["algo"] == "sr" else \
        float(cfg["gamma"]) if cfg["algo"] == "dqn" else 1.0
    no_t = bool(cfg.get("no_t")) or cfg["algo"] == "dqn"  # dqn: return to episode end (network level: 1 under no_t, else H)
    levels = ["disc"] if no_t else [H] if gam < 1 else sorted(set(list(levels) + [H]))
    rows = []
    for i in range(K):
        q = build_sr(cfg, obs_shape, A, {k: v[i] for k, v in d["params"].items()})
        act = lambda x: q(x, H)
        pred = lambda x, aa, lg=None: {h: q(x, H if h == "disc" else h, lg).gather(1, aa[:, None]).squeeze(1).numpy() for h in levels}
        PP, R, AL, D = rollout(g, act, pred, seed=i, eps=eps, rscale=float(cfg.get("reward_scale", 1.0)))
        for h in levels:
            real, val = realised(R, AL, D, None if h == "disc" else h, gam)  # disc (no_t): to the episode end
            rows.append(dict(level=h, bias=float((PP[h] - real)[val].mean()), absreal=float(np.abs(real[val]).mean())))
    res = {}
    for lev in sorted({r["level"] for r in rows}, key=str):
        rr = [r for r in rows if r["level"] == lev]
        b = np.array([r["bias"] for r in rr])
        rel = np.array([r["bias"] / (r["absreal"] + 1) for r in rr])
        res[f"{key}:h{lev}:step{step}"] = dict(n=len(rr), eps=eps, bias=float(b.mean()), rel=float(rel.mean()),
                                               rel_se=float(rel.std(ddof=1) / np.sqrt(len(rel))) if len(rel) > 1 else None,
                                               bias_se=float(b.std(ddof=1) / np.sqrt(len(b))) if len(b) > 1 else None,
                                               absreal=float(np.mean([r["absreal"] for r in rr])),
                                               per_seed=[dict(bias=r["bias"], absreal=r["absreal"]) for r in rr])
        print(f"{g} {key} h={lev!s:5s} step {step:8d} n{len(rr)} bias {b.mean():8.3f} rel {rel.mean():7.3f}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--step", type=int, default=5_000_000)
    p.add_argument("--eps", type=float, default=0.0, help="rollout eps (random-action prob.); 0 = greedy (env randomness stays)")
    p.add_argument("--key", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    res = measure(a.run_dir, a.step, a.eps, key=a.key)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
