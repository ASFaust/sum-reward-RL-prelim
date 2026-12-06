"""rsr.vtrain plus two observers (training itself is unchanged; the wrapper only observes env.step and evaluate):
- counts per agent the training episodes cut by the max_episode_steps cap and the eval episodes still running at the eval_max_steps cap,
  written into each run JSON summary (n_train_truncated, n_train_episodes, n_eval_capped, caps);
- saves every agent's online parameters at each evaluation to <out_dir>/<group>/snaps/<step>.pt (input of rsr/overestimation.py).

usage: python -m rsr.run --config configs/prelim.yaml key=value ...   (same arguments as python -m rsr.vtrain)
"""
import json
import os
import sys

import torch

from . import vtrain as vt
from .config import parse_cli

_orig_make = vt.make_vec_env


def main():
    cfg = parse_cli(sys.argv[1:], vt.DEFAULTS)
    agents = vt.expand_agents(cfg)
    K = len(agents)
    c0 = agents[0]
    cnt = {"tr_trunc": torch.zeros(K), "tr_ep": torch.zeros(K), "ev_cap": torch.zeros(K)}

    def make(backend, name, num_envs, **kw):
        env = _orig_make(backend, name, num_envs, **kw)
        is_eval = kw.get("max_episode_steps") == c0["eval_max_steps"] and num_envs == K * c0["eval_episodes"] \
            and c0["eval_max_steps"] != c0["max_episode_steps"]
        orig_step = env.step

        def step(action):
            out = orig_step(action)
            term, trunc = out[2].view(K, -1).float().cpu(), out[3].view(K, -1).float().cpu()
            if is_eval:
                cnt["ev_cap"] += trunc.sum(1)
            else:
                cnt["tr_trunc"] += trunc.sum(1)
                cnt["tr_ep"] += (term + trunc).clamp(max=1).sum(1)
            return out

        env.step = step
        return env

    vt.make_vec_env = make
    sdir = os.path.join(cfg["out_dir"], cfg["group"], "snaps")
    os.makedirs(sdir, exist_ok=True)
    names = [a["name"] for a in agents]
    _orig_eval = vt.evaluate

    def evaluate(q_all, params, c0_, K_, ph, device, seed, *a, **kw):
        step = seed - cfg["seed"] * 1000  # vtrain passes seed = cfg.seed * 1000 + step
        torch.save(dict(step=step, names=names, params={k: v.detach().cpu().clone() for k, v in params.items()}),
                   os.path.join(sdir, f"{step:08d}.pt"))
        return _orig_eval(q_all, params, c0_, K_, ph, device, seed, *a, **kw)

    vt.evaluate = evaluate
    vt.train(cfg)
    gdir = os.path.join(cfg["out_dir"], cfg["group"])
    for i, a in enumerate(agents):
        f = os.path.join(gdir, a["name"] + ".json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        d["summary"].update(n_train_truncated=int(cnt["tr_trunc"][i]), n_train_episodes=int(cnt["tr_ep"][i]),
                            n_eval_capped=int(cnt["ev_cap"][i]),
                            caps=dict(train_max_episode_steps=c0["max_episode_steps"], eval_max_steps=c0["eval_max_steps"]))
        json.dump(d, open(f, "w"))
    print("CAPS truncated/episodes", [f"{int(a)}/{int(b)}" for a, b in zip(cnt["tr_trunc"], cnt["tr_ep"])],
          "eval capped", [int(x) for x in cnt["ev_cap"]], flush=True)


if __name__ == "__main__":
    main()
