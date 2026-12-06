"""Config defaults and the command-line parser shared by rsr.vtrain and rsr.run.

  python -m rsr.run --config configs/prelim.yaml key=value ...   (values are parsed as YAML; dotted keys set nested entries)
"""
import argparse
import copy

import yaml

DEFAULTS = dict(
    # bookkeeping
    logger="none",  # none | chronist (optional: needs the chronist package; project from $CHRONIST_PROJECT)
    group="dev",
    name=None,
    tags=[],
    seed=0,
    out_dir="runs",
    # env
    env_name="breakout",
    num_envs=1,
    max_episode_steps=10_000,
    sticky_action_prob=0.1,
    # model
    encoder="linear",
    head="action_in",
    embedding_dim=128,
    enc_kwargs={},
    head_kwargs={},
    # replay
    buffer_capacity=10_000,
    # schedule
    total_steps=100_000,
    warmup_steps=1_000,
    replay_ratio=1.0,  # gradient steps per env step
    log_every=1_000,
    eval_every=10_000,
    eval_episodes=32,
    eval_max_steps=5_000,
    eval_beta=0.0,  # 0 -> greedy
    # optimisation
    batch_size=128,
    lr=1e-3,
    adam_eps=1e-8,
    grad_clip=0.0,
    max_history=500,
    reward_loss_weight=1.0,
    sr_loss_weight=1.0,
    horizon_sampling="loguniform",  # loguniform | uniform
    target="online",  # online (the original, no target net) | polyak
    polyak_tau=0.005,
    # horizon curriculum ("dynamic competence"), off by default
    curriculum=None,
    # exploration
    policy=dict(kind="softmax", beta=0.01),
    policy_horizon=None,  # None -> current max horizon
    save_model=False,
)


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = deep_update(dict(d[k]), v)
        else:
            d[k] = v
    return d


def parse_cli(argv, defaults=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", action="append", default=[])
    p.add_argument("overrides", nargs="*")
    a = p.parse_intermixed_args(argv)
    cfg = copy.deepcopy(defaults or DEFAULTS)
    for c in a.config:
        with open(c) as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    for o in a.overrides:
        k, v = o.split("=", 1)
        v = yaml.safe_load(v)
        node = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            node[kk] = dict(node.get(kk) or {})
            node = node[kk]
        node[ks[-1]] = v
    return cfg
