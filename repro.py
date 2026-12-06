"""Reproduce the preliminary table: 7 rows x 6 environments.

  python repro.py final --row ours --env breakout [--gpu 0]   # 5 seeds x 5M env steps at the selected lr / update period
  python repro.py tune  --row ours --env breakout [--gpu 0]   # lr {2 values} x period {1, 4} x 3 seeds x 1M env steps
  python repro.py select                                       # best online AUC per row x env from the tuning runs -> runs/selection.json
  python repro.py bias  --env breakout                         # eps 0 overestimation on the 5M snapshots of every row -> runs/bias_<env>.json
  python repro.py table [--dir results]                        # the three tables + mean ranks (results/ = the shipped runs)

final / tune options: --dry-run (print the command and the resolved per-seed config, train nothing), --steps / --seeds / --eval-every
(shorter smoke runs), --selection <file> (final: take lr / period from a `select` output instead of the paper's selection),
and any trailing key=value is passed to the trainer (e.g. compile=false on CPU).
Runs are written to --dir (default runs/, relative to the current directory): <dir>/final_<env>_<row>/ and <dir>/tune_<env>_<row>_p<period>/.
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ROWS = {  # row -> max_history H, trainer flags, flags that depend on the update period p ({tp} = 1000 // p: target sync every 1000 env steps)
    "dqn": dict(h=500, args=["algo=dqn", "gamma=0.99", "no_t=true", "target=hard"], pargs=["target_period={tp}"]),
    "ddqn": dict(h=500, args=["algo=dqn", "gamma=0.99", "no_t=true", "target=hard"], pargs=["target_period={tp}", "double=true"]),
    "fhtd": dict(h=200, args=["algo=sr"]),
    "maxa": dict(h=200, args=["regret.anchor=submin"]),
    "meana": dict(h=200, args=["algo=dueling"]),
    "ours": dict(h=200, args=[]),
    "ours_gamma": dict(h=500, args=["regret.gamma=0.99"]),
}
NAMES = {"dqn": "DQN", "ddqn": "DDQN", "fhtd": "FHTD (sum-reward Q)", "maxa": "max-A", "meana": "mean-A", "ours": "**ours**",
         "ours_gamma": "ours γ"}
MINATAR = ["breakout", "asterix", "freeway", "seaquest", "space_invaders"]
ENVS = MINATAR + ["2048"]
PERIODS = [1, 4]


def env_args(env):
    if env == "2048":  # pgx 2048: MLP encoder, rewards x 0.01
        return ["env_name=2048", "encoder=linear", "enc_kwargs={}", "reward_scale=0.01"]
    return [f"env_name=minatar_fixed:{env}"]


def lrs(env):
    return [3e-5, 1e-4] if env == "2048" else [1e-4, 3e-4]


# Selected (lr, update period) per row x env: best online AUC of the tuning grid (paper selection).
SELECTED = {
    "dqn": dict(breakout=(3e-4, 4), asterix=(1e-4, 4), freeway=(1e-4, 4), seaquest=(1e-4, 4), space_invaders=(1e-4, 4), **{"2048": (3e-5, 1)}),
    "ddqn": dict(breakout=(3e-4, 1), asterix=(1e-4, 4), freeway=(1e-4, 4), seaquest=(1e-4, 4), space_invaders=(1e-4, 4), **{"2048": (1e-4, 4)}),
    "fhtd": dict(breakout=(3e-4, 1), asterix=(3e-4, 4), freeway=(1e-4, 1), seaquest=(3e-4, 4), space_invaders=(1e-4, 1), **{"2048": (1e-4, 1)}),
    "maxa": dict(breakout=(3e-4, 1), asterix=(3e-4, 4), freeway=(3e-4, 1), seaquest=(3e-4, 4), space_invaders=(3e-4, 1), **{"2048": (1e-4, 1)}),
    "meana": dict(breakout=(3e-4, 1), asterix=(3e-4, 4), freeway=(1e-4, 1), seaquest=(3e-4, 4), space_invaders=(1e-4, 1), **{"2048": (1e-4, 1)}),
    "ours": dict(breakout=(3e-4, 1), asterix=(1e-4, 1), freeway=(1e-4, 1), seaquest=(3e-4, 4), space_invaders=(1e-4, 1), **{"2048": (1e-4, 1)}),
    "ours_gamma": dict(breakout=(3e-4, 1), asterix=(3e-4, 4), freeway=(1e-4, 1), seaquest=(3e-4, 4), space_invaders=(1e-4, 1), **{"2048": (1e-4, 1)}),
}


def fmt(x):
    """A float as YAML reads it back as a float (YAML 1.1 parses "3e-05" as a string)."""
    return repr(float(x)) if "e" not in repr(float(x)) else f"{float(x):.10f}".rstrip("0")


def trainer_args(row, env, period, seed, seeds, steps, eval_every):
    r = ROWS[row]
    frac = 100_000 / (steps - 5000)  # epsilon 1 -> 0.1 over the 100k env steps after the 5000-step random warm-up
    return (["--config", os.path.join(ROOT, "configs", "prelim.yaml"), f"seed={seed}", f"seeds={seeds}", f"total_steps={steps}", f"eval_every={eval_every}",
             f"max_history={r['h']}", f"h_norm={1000 if env == '2048' else 500}",
             f"policy={{kind: greedy, eps: {{start: 1.0, end: 0.1, frac: {frac:.7f}}}}}"]
            + r["args"] + [x.format(tp=1000 // period) for x in r.get("pargs", [])] + env_args(env) + [f"replay_ratio={1 / period}"])


def final_args(row, env, a):
    lr, period = SELECTED[row][env]
    if a.selection:
        s = json.load(open(a.selection))[row][env]
        lr, period = s["lr"], s["period"]
    return [f"group=final_{env}_{row}", f"out_dir={a.dir}"] + trainer_args(
        row, env, period, 61000, a.seeds or 5, a.steps or 5_000_000, a.eval_every or 100_000) + [f"lr={fmt(lr)}"] + a.extra


def tune_args(row, env, period, a):
    lo, hi = lrs(env)
    return [f"group=tune_{env}_{row}_p{period}", f"out_dir={a.dir}"] + trainer_args(
        row, env, period, 60000, a.seeds or 3, a.steps or 1_000_000, a.eval_every or 50_000) + [f"grid={{lr: [{fmt(lo)}, {fmt(hi)}]}}"] + a.extra


def resolve(args):
    """The per-seed configs the trainer builds from these arguments."""
    sys.path.insert(0, ROOT)
    from rsr.config import parse_cli
    from rsr.vtrain import DEFAULTS, expand_agents
    return expand_agents(parse_cli(args, DEFAULTS))


def launch(args, a):
    cmd = [sys.executable, "-m", "rsr.run"] + args
    print(shlex.join(cmd), flush=True)
    if a.dry_run:
        for c in resolve(args):
            print(json.dumps({k: v for k, v in c.items() if k not in ("grid", "variants")}, sort_keys=True))
        return
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               PYTHONPATH=os.pathsep.join([ROOT] + [x for x in [os.environ.get("PYTHONPATH")] if x]))
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    subprocess.run(cmd, env=env, check=True)


def load_runs(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        if "summary" in r and "history" in r:
            out.append(r)
    return out


def online_auc(h, every, total):
    """Mean over consecutive windows of `every` env steps of the mean logged training-episode return in the window."""
    import numpy as np
    st, tr = np.asarray(h.get("step", [])), np.asarray(h.get("train_return", []))
    w = [tr[(st > e - every) & (st <= e)].mean() for e in range(every, total + 1, every) if ((st > e - every) & (st <= e)).any()]
    return float(np.mean(w)) if w else float("nan")


def select(a):
    import numpy as np
    sel = {}
    for row in ROWS:
        for env in ENVS:
            cells = {}
            for p in PERIODS:
                for r in load_runs(os.path.join(a.dir, f"tune_{env}_{row}_p{p}")):
                    cells.setdefault((float(r["config"]["lr"]), p), []).append(
                        online_auc(r["history"], 50_000, int(r["config"]["total_steps"])))
            if not cells:
                continue
            (lr, p), _ = max(cells.items(), key=lambda kv: np.mean(kv[1]))
            sel.setdefault(row, {})[env] = dict(lr=lr, period=p, online_auc={f"lr{k[0]:g}_p{k[1]}": float(np.mean(v)) for k, v in cells.items()},
                                                n_seeds={f"lr{k[0]:g}_p{k[1]}": len(v) for k, v in cells.items()})
            same = np.isclose(lr, SELECTED[row][env][0]) and p == SELECTED[row][env][1]
            print(f"{row:10s} {env:15s} lr {lr:g} period {p}   (paper: lr {SELECTED[row][env][0]:g} period {SELECTED[row][env][1]}"
                  f"{'' if same else ', DIFFERENT'})")
    out = os.path.join(a.dir, "selection.json")
    json.dump(sel, open(out, "w"), indent=1)
    print("wrote", out)


def bias(a):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, ROOT)
    from rsr.overestimation import measure
    res = {}
    for row in a.rows or list(ROWS):
        d = os.path.join(a.dir, f"final_{a.env}_{row}")
        if not glob.glob(os.path.join(d, "snaps", "*.pt")):
            print(f"{row}: no snapshots in {d}, skipped")
            continue
        res.update(measure(d, a.step, eps=0.0, key=row))
    out = os.path.join(a.dir, f"bias_{a.env}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


def table(a):
    import numpy as np
    lvl = {"ours_gamma": "h500", "dqn": "hdisc", "ddqn": "hdisc"}

    def ms(x):
        x = np.array(x)
        return f"{x.mean():.1f} ± {x.std(ddof=1) / np.sqrt(len(x)):.1f}" if len(x) > 1 else "–"

    means = {}  # column -> row -> env -> mean (for the ranks)
    for col, key in [("Final score", "final_eval"), ("Eval AUC", "mean_eval"), ("Overestimation (ε 0, 5M)", None)]:
        print(f"\n**{col}**\n")
        print("| Row | " + " | ".join(ENVS) + " |")
        print("|---|" + "---|" * len(ENVS))
        for row in ROWS:
            cells = []
            for env in ENVS:
                if key is None:
                    f = os.path.join(a.dir, f"bias_{env}.json")
                    b = json.load(open(f)).get(f"{row}:{lvl.get(row, 'h200')}:step5000000") if os.path.exists(f) else None
                    cells.append(f"{b['rel']:.2f} ± {b['rel_se']:.2f}" if b else "pending")
                    if b:
                        means.setdefault(col, {}).setdefault(row, {})[env] = b["rel"]
                else:
                    x = [r["summary"][key] for r in load_runs(os.path.join(a.dir, f"final_{env}_{row}"))]
                    cells.append(ms(x) if len(x) == 5 else "pending")
                    if len(x) == 5:
                        means.setdefault(col, {}).setdefault(row, {})[env] = float(np.mean(x))
            print(f"| {NAMES[row]} | " + " | ".join(cells) + " |")
    # Mean rank: per env, rank the 7 rows by their mean (1 = best: highest score / AUC, lowest overestimation; ties share the
    # average rank), then average over the envs. Only envs where every row has a value count.
    ranks = {}
    for col in means:
        envs = [e for e in ENVS if all(e in means[col].get(r, {}) for r in ROWS)]
        for env in envs:
            v = {r: means[col][r][env] * (1 if col.startswith("Over") else -1) for r in ROWS}
            for r in ROWS:
                ranks.setdefault(col, {}).setdefault(r, []).append(1 + sum(x < v[r] for x in v.values()) + 0.5 * (sum(x == v[r] for x in v.values()) - 1))
    print("\n**Mean rank over the environments (1 = best)**\n")
    if not ranks:
        print("no environment has values for every row yet")
        return
    cols = list(ranks)
    print("| Row | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for r in ROWS:
        print(f"| {NAMES[r]} | " + " | ".join(f"{np.mean(ranks[c][r]):.2f}" for c in cols) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("final", "tune"):
        s = sub.add_parser(name)
        s.add_argument("--row", required=True, choices=list(ROWS))
        s.add_argument("--env", required=True, choices=ENVS)
        s.add_argument("--gpu", default=None)
        s.add_argument("--dir", default="runs")
        s.add_argument("--dry-run", action="store_true")
        s.add_argument("--steps", type=int, default=None)
        s.add_argument("--seeds", type=int, default=None)
        s.add_argument("--eval-every", type=int, default=None)
        if name == "final":
            s.add_argument("--selection", default=None)
        s.add_argument("extra", nargs="*", help="extra trainer overrides key=value")
    s = sub.add_parser("select")
    s.add_argument("--dir", default="runs")
    s = sub.add_parser("bias")
    s.add_argument("--env", required=True, choices=ENVS)
    s.add_argument("--dir", default="runs")
    s.add_argument("--rows", nargs="*", default=None, choices=list(ROWS))
    s.add_argument("--step", type=int, default=5_000_000, help="snapshot step (the nearest saved one is used)")
    s = sub.add_parser("table")
    s.add_argument("--dir", default="results")
    a = p.parse_args()
    if a.cmd == "final":
        launch(final_args(a.row, a.env, a), a)
    elif a.cmd == "tune":
        for period in PERIODS:
            launch(tune_args(a.row, a.env, period, a), a)
    else:
        {"select": select, "bias": bias, "table": table}[a.cmd](a)


if __name__ == "__main__":
    main()
