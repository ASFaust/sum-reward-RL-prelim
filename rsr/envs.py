"""Batched pgx environments living on the GPU, exchanged with torch via DLPack.

Every env auto-resets. `step` returns the transition the agent saw
(next_obs is the *pre-reset* observation, so bootstrapping is correct), and
separately the observation the agent acts on next.
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import pgx
import torch

MINATAR = ["breakout", "asterix", "freeway", "seaquest", "space_invaders"]


def _pgx_id(name):
    name = str(name)
    return f"minatar-{name}" if name in MINATAR else name


def _to_torch(x):
    # Wait for JAX's async compute before torch reads the buffer: without this, torch (on its own CUDA stream) can read
    # a buffer JAX has not finished writing. Seen as garbage eval returns (~1e34) in 2 of ~2,600 runs (freeway, heavy GPU sharing).
    x.block_until_ready()
    return torch.from_dlpack(x)


class VecEnv:
    def __init__(self, name, num_envs, seed=0, max_episode_steps=10_000, sticky_action_prob=0.1):
        name = str(name)
        self.env = pgx.make(_pgx_id(name))
        if name in MINATAR:
            self.env.sticky_action_prob = float(sticky_action_prob)
        self.name = name
        self.num_envs = num_envs
        self.num_actions = self.env.num_actions
        self.obs_shape = tuple(self.env.observation_shape)
        self.max_episode_steps = max_episode_steps
        self.key = jax.random.PRNGKey(seed)
        env = self.env
        T = max_episode_steps

        def init(key):
            keys = jax.random.split(key, num_envs)
            return jax.vmap(env.init)(keys)

        def step(state, ep_len, action, key):
            k_step, k_reset = jax.random.split(key)
            keys = jax.random.split(k_step, num_envs)
            nstate = jax.vmap(env.step)(state, action, keys)
            reward = nstate.rewards[:, 0].astype(jnp.float32)
            term = nstate.terminated
            ep_len = ep_len + 1
            trunc = (ep_len >= T) & ~term
            end = term | trunc
            next_obs = nstate.observation
            rkeys = jax.random.split(k_reset, num_envs)
            rstate = jax.vmap(env.init)(rkeys)
            state = jax.tree_util.tree_map(
                lambda r, n: jnp.where(end.reshape((-1,) + (1,) * (n.ndim - 1)), r, n), rstate, nstate
            )
            ep_len = jnp.where(end, 0, ep_len)
            return (state, ep_len, next_obs, reward, term, trunc, state.observation,
                    nstate.legal_action_mask, state.legal_action_mask)

        self._init = jax.jit(init)
        self._step = jax.jit(step)

    def reset(self):
        self.key, k = jax.random.split(self.key)
        self.state = self._init(k)
        self.ep_len = jnp.zeros(self.num_envs, jnp.int32)
        self.legal = _to_torch(self.state.legal_action_mask)
        return _to_torch(self.state.observation)

    def step(self, action: torch.Tensor):
        """action: torch int tensor (N,). Returns torch tensors on GPU:
        next_obs (pre-reset), reward, terminated, truncated, obs (post-reset).
        Legal-action masks: self.next_legal (for next_obs) and self.legal (for obs)."""
        a = jax.dlpack.from_dlpack(action.int().contiguous())
        self.key, k = jax.random.split(self.key)
        (self.state, self.ep_len, next_obs, rew, term, trunc, obs, nl, l) = self._step(self.state, self.ep_len, a, k)
        self.next_legal, self.legal = _to_torch(nl), _to_torch(l)
        return (_to_torch(next_obs), _to_torch(rew), _to_torch(term), _to_torch(trunc), _to_torch(obs))


class MinAtarFixedVecEnv(VecEnv):
    """VecEnv interface on rsr/minatar_jax: pgx-style JAX MinAtar fixed to match the original python MinAtar 1.0.15
    (6 actions, sticky 0.1, ramping on). Selected by env_name="minatar_fixed:<game>". As in minatar.Environment, the
    sticky-action memory (last executed action) is not cleared when an episode ends and the env resets."""

    def __init__(self, name, num_envs, seed=0, max_episode_steps=10_000, sticky_action_prob=0.1):
        from . import minatar_jax
        name = str(name)
        assert name in minatar_jax.GAMES, name
        self.env = env = minatar_jax.make(name, sticky_action_prob=float(sticky_action_prob))
        self.name = f"minatar_fixed:{name}"
        self.num_envs = num_envs
        self.num_actions = env.num_actions
        self.obs_shape = tuple(env.observation_shape)
        self.max_episode_steps = T = max_episode_steps
        self.key = jax.random.PRNGKey(seed)

        def init(key):
            return jax.vmap(env.init)(jax.random.split(key, num_envs))

        def step(state, ep_len, action, key):
            k_step, k_reset = jax.random.split(key)
            nstate = jax.vmap(env.step)(state, action, jax.random.split(k_step, num_envs))
            reward = nstate.rewards[:, 0].astype(jnp.float32)
            term = nstate.terminated
            ep_len = ep_len + 1
            trunc = (ep_len >= T) & ~term
            end = term | trunc
            next_obs = nstate.observation
            rstate = jax.vmap(env.init)(jax.random.split(k_reset, num_envs))
            rstate = rstate.replace(_last_action=nstate._last_action)  # sticky memory survives the reset (original)
            state = jax.tree_util.tree_map(
                lambda r, n: jnp.where(end.reshape((-1,) + (1,) * (n.ndim - 1)), r, n), rstate, nstate
            )
            ep_len = jnp.where(end, 0, ep_len)
            return (state, ep_len, next_obs, reward, term, trunc, state.observation,
                    nstate.legal_action_mask, state.legal_action_mask)

        self._init = jax.jit(init)
        self._step = jax.jit(step)


def make_vec_env(backend, name, num_envs, **kw):
    """backend: unused (kept for the config key env_backend). minatar_fixed:<game> -> rsr/minatar_jax; anything else -> pgx (e.g. 2048)."""
    name = str(name)
    if name.startswith("minatar_fixed:"):  # JAX MinAtar matching python MinAtar 1.0.15 (rsr/minatar_jax)
        return MinAtarFixedVecEnv(name.split(":", 1)[1], num_envs, **kw)
    return VecEnv(name, num_envs, **kw)
