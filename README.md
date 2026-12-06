# Sum-reward RL: preliminary table

Preliminary comparison of a horizon-conditioned sum-reward value method ("ours") with DQN, Double DQN, fixed-horizon TD (FHTD) and two
dueling-style horizon-conditioned baselines (max-A, mean-A), on five MinAtar games and 2048. All seven rows run in the same trainer with
the same network, replay, exploration and evaluation, and get the same tuning budget (2 learning rates × 2 update periods × 3 seeds × 1M
steps, selected by online AUC). The finals are 5M env steps × 5 seeds. This branch holds only the code for these runs, their result files
and the driver `repro.py`.

## Algorithms

Notation: transition $(s,a,r,s')$, $d$ = termination, $L(s)$ = legal actions, $h$ = remaining horizon, $\mathrm{sg}$ = stop-gradient.
Horizon rows take $h$ as one scalar input $\varphi(h)=\ln h/\ln h_{norm}$ ($h_{norm}$ = 500 on MinAtar, 1000 on 2048); in training
$h$ is drawn log-uniformly on $1..H$ per sample ($h=\min(\lfloor (H+1)^u\rfloor,H)$, $u\sim U[0,1)$), level 1 bootstraps to nothing;
acting and evaluation use $h=H$. All losses are squared errors, batch means. Target network only for DQN / DDQN; the horizon rows
bootstrap from the online network under stop-gradient.

- **DQN**: $Q(s,\cdot)$ = network output, no horizon input. $y=r+\gamma(1-d)\max_{a'\in L(s')}Q_{\bar\theta}(s',a')$, loss $(Q(s,a)-y)^2$.
  γ = 0.99, bootstraps to the episode end. Hard target network, copied every 1000 env steps. Double: no.
- **DDQN**: as DQN with $y=r+\gamma(1-d)\,Q_{\bar\theta}(s',\arg\max_{a'\in L(s')}Q_\theta(s',a'))$. Double: yes.
- **FHTD (sum-reward Q)**: $Q(s,a,h)$ = network output. $y=r+(1-d)\,\mathbb 1[h>1]\max_{a'\in L(s')}\mathrm{sg}\,Q(s',a',h-1)$,
  loss $(Q(s,a,h)-y)^2$. γ = 1, H = 200. No target network, no Double.
- **max-A**: outputs $V$, $\tilde g$; $g=\tilde g-\min_{b\in L(s)}\tilde g_b$, $Q=V-g$ (dueling with max subtraction, $A=-g$).
  $y=r+(1-d)\,\mathbb 1[h>1]\,\mathrm{sg}\,V(s',h-1)$, loss $(V(s,h)-g(s,a,h)-y)^2$. γ = 1, H = 200. No target network, no Double.
- **mean-A**: outputs $V$, $A$; $Q=V+A_a-\frac1{|L(s)|}\sum_{b\in L(s)}A_b$. $y=r+(1-d)\,\mathbb 1[h>1]\max_{a'\in L(s')}\mathrm{sg}\,Q(s',a',h-1)$,
  loss $(Q(s,a,h)-y)^2$. γ = 1, H = 200. No target network, no Double.
- **ours**: outputs $V$, $g$ (no normalisation), $Q=V-g$. $y=r+(1-d)\,\mathbb 1[h>1]\,\mathrm{sg}\,V(s',h-1)$,
  loss $(V(s,h)-g(s,a,h)-y)^2+\tfrac12\big[(\min_{b\in L(s)}g(s,b,1))^2+(\min_{b\in L(s)}g(s,b,h))^2\big]$. γ = 1, H = 200.
  No target network, no Double.
- **ours γ**: as ours with $y=r+0.99\,(1-d)\,\mathbb 1[h>1]\,\mathrm{sg}\,V(s',h-1)$, H = 500.

## Shared hyperparameters

| Setting | Value |
|---|---|
| Network (MinAtar) | conv 16 × 3×3, stride 1, no padding, SiLU → flatten → concat $\varphi(h)$ → FC 128, SiLU → out |
| Network (2048) | MLP: flatten (4×4×31 one-hot) → FC 128, SiLU → concat $\varphi(h)$ → FC 128, SiLU → out |
| Outputs | A (DQN, DDQN, FHTD), A + 1 (V and g or A: max-A, mean-A, ours, ours γ) |
| Optimiser | Adam, β 0.9 / 0.999, ε 1e-8, constant lr, no weight decay, no gradient clipping, no Huber loss |
| Batch, replay | 128, uniform from a 100k FIFO buffer; 1-step targets |
| Warm-up | 5000 env steps of uniformly random (legal) actions |
| Exploration | ε-greedy, ε 1 → 0.1 linearly over env steps 5k–105k, then 0.1 |
| Update period p | one gradient step every p env steps |
| Episode caps | training 10 000 steps (time-limit end = truncation, bootstrapped); evaluation 5000 steps |
| Environments | MinAtar (JAX port matching python MinAtar 1.0.15): all 6 actions, sticky actions 0.1 (also in evaluation), difficulty ramping on. 2048 (pgx): illegal moves masked, rewards × 0.01 |
| Budget | 5M env steps, seeds 61000–61004 |
| Evaluation | every 100k steps, 32 greedy episodes (ε 0) at h = H |
| Tuning | lr ∈ {1e-4, 3e-4} (MinAtar) or {3e-5, 1e-4} (2048) × p ∈ {1, 4}, 3 seeds (60000–60002) × 1M steps; pick the best online AUC (mean training-episode return over 50k-step windows, averaged over the run and the seeds) |

## Selected lr / update period

| Row | breakout | asterix | freeway | seaquest | space_invaders | 2048 |
|---|---|---|---|---|---|---|
| DQN | 3e-4 / 4 | 1e-4 / 4 | 1e-4 / 4 | 1e-4 / 4 | 1e-4 / 4 | 3e-5 / 1 |
| DDQN | 3e-4 / 1 | 1e-4 / 4 | 1e-4 / 4 | 1e-4 / 4 | 1e-4 / 4 | 1e-4 / 4 |
| FHTD | 3e-4 / 1 | 3e-4 / 4 | 1e-4 / 1 | 3e-4 / 4 | 1e-4 / 1 | 1e-4 / 1 |
| max-A | 3e-4 / 1 | 3e-4 / 4 | 3e-4 / 1 | 3e-4 / 4 | 3e-4 / 1 | 1e-4 / 1 |
| mean-A | 3e-4 / 1 | 3e-4 / 4 | 1e-4 / 1 | 3e-4 / 4 | 1e-4 / 1 | 1e-4 / 1 |
| ours | 3e-4 / 1 | 1e-4 / 1 | 1e-4 / 1 | 3e-4 / 4 | 1e-4 / 1 | 1e-4 / 1 |
| ours γ | 3e-4 / 1 | 3e-4 / 4 | 1e-4 / 1 | 3e-4 / 4 | 1e-4 / 1 | 1e-4 / 1 |

## Overestimation

Per seed, the 5M network acts greedily (ε 0, at h = H) in 32 fresh episodes; for every visited (s, a) with a complete window, bias = mean(prediction − realised), reported as rel = bias / (mean |realised| + 1), mean ± s.e. over the 5 seeds.
Realised: DQN / DDQN the 0.99-discounted return to the episode end ($Q(s,a)$); ours γ the 0.99-discounted 500-step sum ($Q(s,a,500)$); FHTD, max-A, mean-A, ours the undiscounted 200-step sum ($Q(s,a,200)$). The estimands differ, so the rows are not on one scale.

## Results

Final score = evaluation return at 5M; Eval AUC = mean of the 50 evaluation returns; mean ± s.e. over 5 seeds. 2048 returns are in units of 0.01 × game score. Mean rank: per environment the rows are ranked by their mean (1 = best: highest score / AUC, lowest overestimation), then averaged over the 6 environments.
The numbers come from `results/`: `final_<env>_<row>/s<seed>.json` (config, summary, learning curves of each of the 210 final runs) and
`bias_<env>.json`; `python repro.py table` prints them.

**Final score**

| Row | breakout | asterix | freeway | seaquest | space_invaders | 2048 |
|---|---|---|---|---|---|---|
| DQN | 35.0 ± 4.2 | 16.1 ± 1.4 | 44.2 ± 1.6 | 20.2 ± 1.9 | 114.8 ± 12.6 | 39.8 ± 2.6 |
| DDQN | 31.4 ± 2.7 | 17.8 ± 1.0 | 45.6 ± 0.9 | 22.5 ± 2.0 | 110.5 ± 6.6 | 48.5 ± 3.3 |
| FHTD (sum-reward Q) | 34.4 ± 3.9 | 12.2 ± 1.4 | 45.5 ± 5.9 | 23.5 ± 4.6 | 125.9 ± 4.6 | 41.2 ± 2.5 |
| max-A | 47.4 ± 6.3 | 19.1 ± 4.1 | 23.1 ± 6.1 | 26.2 ± 4.2 | 93.3 ± 7.9 | 37.7 ± 2.3 |
| mean-A | 38.6 ± 1.7 | 17.1 ± 2.4 | 52.1 ± 3.1 | 39.5 ± 3.8 | 95.2 ± 3.7 | 48.5 ± 2.2 |
| **ours** | 41.2 ± 3.9 | 22.7 ± 1.4 | 50.3 ± 1.8 | 33.1 ± 4.3 | 116.4 ± 14.4 | 43.8 ± 1.8 |
| ours γ | 39.6 ± 5.9 | 23.6 ± 2.5 | 50.7 ± 1.4 | 34.9 ± 7.4 | 132.0 ± 7.6 | 38.8 ± 3.2 |

**Eval AUC**

| Row | breakout | asterix | freeway | seaquest | space_invaders | 2048 |
|---|---|---|---|---|---|---|
| DQN | 29.2 ± 0.9 | 16.0 ± 0.5 | 42.9 ± 0.4 | 25.5 ± 1.3 | 91.2 ± 2.4 | 40.9 ± 1.2 |
| DDQN | 22.0 ± 0.6 | 16.1 ± 0.5 | 42.4 ± 0.6 | 25.1 ± 1.1 | 90.5 ± 3.5 | 43.4 ± 0.4 |
| FHTD (sum-reward Q) | 30.8 ± 0.2 | 18.4 ± 0.2 | 42.9 ± 3.5 | 23.3 ± 1.4 | 74.5 ± 1.3 | 42.5 ± 1.1 |
| max-A | 32.2 ± 2.4 | 14.4 ± 1.0 | 17.2 ± 2.9 | 11.9 ± 0.4 | 67.2 ± 2.6 | 37.5 ± 1.1 |
| mean-A | 31.0 ± 1.1 | 19.1 ± 0.5 | 46.7 ± 1.9 | 28.0 ± 1.5 | 86.2 ± 2.3 | 46.4 ± 1.0 |
| **ours** | 33.2 ± 1.7 | 15.6 ± 0.3 | 49.5 ± 1.0 | 19.2 ± 1.7 | 96.7 ± 4.5 | 42.3 ± 1.0 |
| ours γ | 34.7 ± 0.9 | 17.9 ± 1.3 | 47.8 ± 1.2 | 19.4 ± 1.6 | 103.7 ± 1.6 | 37.9 ± 0.4 |

**Overestimation (ε 0, 5M)**

| Row | breakout | asterix | freeway | seaquest | space_invaders | 2048 |
|---|---|---|---|---|---|---|
| DQN | 0.83 ± 0.09 | 1.04 ± 0.06 | 0.29 ± 0.02 | 0.78 ± 0.05 | 0.39 ± 0.02 | 0.27 ± 0.02 |
| DDQN | 0.58 ± 0.13 | 0.68 ± 0.07 | 0.21 ± 0.02 | 0.61 ± 0.05 | 0.31 ± 0.01 | 0.19 ± 0.02 |
| FHTD (sum-reward Q) | 2.23 ± 0.41 | 7.82 ± 3.11 | 0.71 ± 0.39 | 1.73 ± 0.38 | 0.60 ± 0.03 | 0.34 ± 0.04 |
| max-A | 0.96 ± 0.18 | 0.84 ± 0.23 | 1.11 ± 0.19 | 0.78 ± 0.13 | 0.30 ± 0.02 | 0.14 ± 0.03 |
| mean-A | 4.26 ± 1.50 | 5.82 ± 1.26 | 0.33 ± 0.06 | 1.24 ± 0.15 | 0.56 ± 0.07 | 0.19 ± 0.02 |
| **ours** | 0.57 ± 0.07 | 0.79 ± 0.14 | 0.24 ± 0.04 | 0.71 ± 0.07 | 0.35 ± 0.04 | 0.08 ± 0.05 |
| ours γ | 0.51 ± 0.08 | 0.43 ± 0.06 | 0.17 ± 0.01 | 0.61 ± 0.10 | 0.24 ± 0.01 | 0.12 ± 0.02 |

**Mean rank over the environments (1 = best)**

| Row | Final score | Eval AUC | Overestimation (ε 0, 5M) |
|---|---|---|---|
| DQN | 5.50 | 4.33 | 4.83 |
| DDQN | 4.67 | 4.33 | 2.50 |
| FHTD (sum-reward Q) | 4.83 | 4.00 | 6.67 |
| max-A | 4.83 | 6.33 | 4.17 |
| mean-A | 3.00 | 2.50 | 5.83 |
| **ours** | 2.67 | 3.50 | 2.67 |
| ours γ | 2.50 | 3.00 | 1.33 |

The overestimation rank mixes estimands (discounted return to the episode end, 200-step sum, discounted 500-step sum; see Overestimation above), so it is indicative only.

Caveats: on 2048 every row uses the MLP above, not a convolution. MinAtar keeps sticky actions 0.1 during evaluation and the
overestimation rollouts.

## Reproduce

Code: https://github.com/ASFaust/sum-reward-RL-prelim/tree/88668b807dc3c1fa5074cc26346e0a94ee3063ec

```
pip install -r requirements.txt
```

Finals (5 seeds each, written to `runs/final_<env>_<row>/`; `--gpu N` selects a GPU, `--dry-run` prints the trainer command and config):

```
python repro.py final --row dqn --env breakout
python repro.py final --row dqn --env asterix
python repro.py final --row dqn --env freeway
python repro.py final --row dqn --env seaquest
python repro.py final --row dqn --env space_invaders
python repro.py final --row dqn --env 2048
python repro.py final --row ddqn --env breakout
python repro.py final --row ddqn --env asterix
python repro.py final --row ddqn --env freeway
python repro.py final --row ddqn --env seaquest
python repro.py final --row ddqn --env space_invaders
python repro.py final --row ddqn --env 2048
python repro.py final --row fhtd --env breakout
python repro.py final --row fhtd --env asterix
python repro.py final --row fhtd --env freeway
python repro.py final --row fhtd --env seaquest
python repro.py final --row fhtd --env space_invaders
python repro.py final --row fhtd --env 2048
python repro.py final --row maxa --env breakout
python repro.py final --row maxa --env asterix
python repro.py final --row maxa --env freeway
python repro.py final --row maxa --env seaquest
python repro.py final --row maxa --env space_invaders
python repro.py final --row maxa --env 2048
python repro.py final --row meana --env breakout
python repro.py final --row meana --env asterix
python repro.py final --row meana --env freeway
python repro.py final --row meana --env seaquest
python repro.py final --row meana --env space_invaders
python repro.py final --row meana --env 2048
python repro.py final --row ours --env breakout
python repro.py final --row ours --env asterix
python repro.py final --row ours --env freeway
python repro.py final --row ours --env seaquest
python repro.py final --row ours --env space_invaders
python repro.py final --row ours --env 2048
python repro.py final --row ours_gamma --env breakout
python repro.py final --row ours_gamma --env asterix
python repro.py final --row ours_gamma --env freeway
python repro.py final --row ours_gamma --env seaquest
python repro.py final --row ours_gamma --env space_invaders
python repro.py final --row ours_gamma --env 2048
```

Overestimation on the 5M snapshots, then the tables (`--dir runs` reads your runs, the default `results/` the shipped ones):

```
python repro.py bias --env breakout
python repro.py bias --env asterix
python repro.py bias --env freeway
python repro.py bias --env seaquest
python repro.py bias --env space_invaders
python repro.py bias --env 2048
python repro.py table --dir runs
```

Optional, tuning and selection (per row × env; `final --selection runs/selection.json` then uses your selection):

```
python repro.py tune --row ours --env breakout
python repro.py select
```

## License

GPL-3.0 (see `LICENSE`), as required by the vendored MinAtar JAX port in `rsr/minatar_jax/` (from pgx, GPL-3.0).
