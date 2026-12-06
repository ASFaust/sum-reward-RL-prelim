"""MinAtar/Seaquest: A fork of github.com/kenjyoung/MinAtar

The authors of original MinAtar implementation are:
    * Kenny Young (kjyoung@ualberta.ca)
    * Tian Tian (ttian@ualberta.ca)
The original MinAtar implementation is distributed under GNU General Public License v3.0
    * https://github.com/kenjyoung/MinAtar/blob/master/License.txt

Vendored into rsr from pgx 2.6.0 (pgx/minatar/seaquest.py, same GPL-3.0 licence, see LICENSE in this folder) and
modified to match the original python MinAtar 1.0.15. Every change is marked "rsr-fix".
Randomness comes from uniform draws (`_draws`), so tests can replay the same draws into the original package.
"""
from typing import Literal, Optional

import jax
import jax.lax as lax
from jax import numpy as jnp

import pgx.core as core
from pgx._src.struct import dataclass
from pgx._src.types import Array, PRNGKey

RAMP_INTERVAL: Array = jnp.int32(100)
MAX_OXYGEN: Array = jnp.int32(200)
INIT_SPAWN_SPEED: Array = jnp.int32(20)
DIVER_SPAWN_SPEED: Array = jnp.int32(30)
INIT_MOVE_INTERVAL: Array = jnp.int32(5)
SHOT_COOL_DOWN: Array = jnp.int32(5)
ENEMY_SHOT_INTERVAL: Array = jnp.int32(10)
ENEMY_MOVE_INTERVAL: Array = jnp.int32(5)
DIVER_MOVE_INTERVAL: Array = jnp.int32(5)


ZERO: Array = jnp.int32(0)
NINE: Array = jnp.int32(9)
TRUE: Array = jnp.bool_(True)
FALSE: Array = jnp.bool_(False)
N_ENEMIES = 64  # rsr-fix (was 25)
N_E_BULLETS = 80  # rsr-fix (was 25)


@dataclass
class State(core.State):
    current_player: Array = jnp.int32(0)
    observation: Array = jnp.zeros((10, 10, 10), dtype=jnp.bool_)
    rewards: Array = jnp.zeros(1, dtype=jnp.float32)  # (1,)
    terminated: Array = FALSE
    truncated: Array = FALSE
    legal_action_mask: Array = jnp.ones(6, dtype=jnp.bool_)  # rsr-fix: 6 actions
    _step_count: Array = jnp.int32(0)
    # --- MinAtar Seaquest specific ---
    _oxygen: Array = MAX_OXYGEN
    _diver_count: Array = ZERO
    _sub_x: Array = jnp.int32(5)
    _sub_y: Array = ZERO
    _sub_or: Array = FALSE
    _f_bullets: Array = -jnp.ones((5, 3), dtype=jnp.int32)
    # rsr-fix: capacities raised from 25 so they cannot overflow (pgx overwrote slot 0 when full). Bounds: an enemy lives
    # <= 10 * (move_speed + 1) + 1 <= 61 steps and at most one spawns per step, so <= 62 fish + subs; each sub has at most
    # one live bullet (fires every 11 steps, a bullet lives <= 10 steps) plus subs removed in the last 10 steps.
    _e_bullets: Array = -jnp.ones((N_E_BULLETS, 3), dtype=jnp.int32)
    _e_fish: Array = -jnp.ones((N_ENEMIES, 4), dtype=jnp.int32)
    _e_subs: Array = -jnp.ones((N_ENEMIES, 5), dtype=jnp.int32)
    _divers: Array = -jnp.ones((5, 4), dtype=jnp.int32)  # <= 2
    _e_spawn_speed: Array = INIT_SPAWN_SPEED
    _e_spawn_timer: Array = INIT_SPAWN_SPEED
    _d_spawn_timer: Array = DIVER_SPAWN_SPEED
    _move_speed: Array = INIT_MOVE_INTERVAL
    _ramp_index: Array = ZERO
    _shot_timer: Array = ZERO
    _surface: Array = TRUE
    _terminal: Array = FALSE
    _last_action: Array = ZERO

    @property
    def env_id(self) -> core.EnvId:
        return "minatar-seaquest"

    def to_svg(
        self,
        *,
        color_theme: Optional[Literal["light", "dark"]] = None,
        scale: Optional[float] = None,
    ) -> str:
        del color_theme, scale
        from pgx.minatar.utils import visualize_minatar

        return visualize_minatar(self)

    def save_svg(
        self,
        filename,
        *,
        color_theme: Optional[Literal["light", "dark"]] = None,
        scale: Optional[float] = None,
    ) -> None:
        from pgx.minatar.utils import visualize_minatar

        visualize_minatar(self, filename)


class MinAtarSeaquest(core.Env):
    def __init__(
        self,
        *,
        sticky_action_prob: float = 0.1,
    ):
        super().__init__()
        self.sticky_action_prob: float = sticky_action_prob
        # rsr-fix: full 6-action set as in the original (Environment.num_actions() == 6); pgx used the minimal set
        self.legal_action_mask = jnp.ones(6, dtype=jnp.bool_)

    def step(
        self, state: core.State, action: Array, key: Optional[Array] = None
    ) -> core.State:
        assert key is not None, (
            "v2.0.0 changes the signature of step. Please specify PRNGKey at the third argument:\n\n"
            "  * <  v2.0.0: step(state, action)\n"
            "  * >= v2.0.0: step(state, action, key)\n\n"
            "See v2.0.0 release note for more details:\n\n"
            "  https://github.com/sotetsuk/pgx/releases/tag/v2.0.0"
        )
        return super().step(state, action, key)

    def _init(self, key: PRNGKey) -> State:
        state = State()
        state = state.replace(legal_action_mask=self.legal_action_mask)  # type: ignore
        return state

    def _step(self, state: core.State, action, key) -> State:
        assert isinstance(state, State)
        state = state.replace(legal_action_mask=self.legal_action_mask)  # type: ignore
        return _step(state, action, key, self.sticky_action_prob)  # type: ignore

    def _observe(self, state: core.State, player_id: Array) -> Array:
        assert isinstance(state, State)
        return _observe(state)

    @property
    def id(self) -> core.EnvId:
        return "minatar-seaquest"

    @property
    def version(self) -> str:
        return "v1"

    @property
    def num_players(self):
        return 1


# rsr-fix: randomness as uniform draws (replayable): step = [sticky, enemy_lr, is_sub, enemy_y, diver_lr, diver_y], init = none
N_DRAWS_STEP = 6
N_DRAWS_INIT = 0


def _step(
    state: State,
    action: Array,
    key,
    sticky_action_prob,
):
    return _step_from_draws(state, action, jax.random.uniform(key, (N_DRAWS_STEP,)), sticky_action_prob)


def _init_from_draws(u) -> State:
    return State()  # type: ignore


def _step_from_draws(state: State, action, u, sticky_action_prob):
    action = jnp.int32(action)
    # sticky action
    action = jax.lax.cond(
        u[0] < sticky_action_prob,
        lambda: state._last_action,
        lambda: action,
    )
    enemy_lr = u[1] < 0.5  # rand() < 1/2
    is_sub = u[2] < 1 / 3  # rand() < 1/3
    enemy_y = 1 + jnp.int32(jnp.floor(u[3] * 8))  # randint(low=1, high=9)
    diver_lr = u[4] < 0.5
    diver_y = 1 + jnp.int32(jnp.floor(u[5] * 8))
    return _step_det(
        state, action, enemy_lr, is_sub, enemy_y, diver_lr, diver_y
    )


def _step_det(
    state: State,
    action: Array,
    enemy_lr,
    is_sub,
    enemy_y,
    diver_lr,
    diver_y,
):
    ramping = TRUE

    oxygen = state._oxygen
    diver_count = state._diver_count
    sub_x = state._sub_x
    sub_y = state._sub_y
    sub_or = state._sub_or
    f_bullets = state._f_bullets
    e_bullets = state._e_bullets
    e_fish = state._e_fish
    e_subs = state._e_subs
    divers = state._divers
    e_spawn_speed = state._e_spawn_speed
    e_spawn_timer = state._e_spawn_timer
    d_spawn_timer = state._d_spawn_timer
    move_speed = state._move_speed
    ramp_index = state._ramp_index
    shot_timer = state._shot_timer
    surface = state._surface
    terminal = state._terminal

    r = jnp.float32(0)

    # Spawn enemy if timer is up
    e_subs, e_fish = lax.cond(
        e_spawn_timer == 0,
        lambda: _spawn_enemy(
            e_subs, e_fish, move_speed, enemy_lr, is_sub, enemy_y
        ),
        lambda: (e_subs, e_fish),
    )
    e_spawn_timer = lax.cond(
        e_spawn_timer == 0, lambda: e_spawn_speed, lambda: e_spawn_timer
    )

    # Spawn diver if timer is up
    divers, d_spawn_timer = lax.cond(
        d_spawn_timer == 0,
        lambda: (_spawn_diver(divers, diver_lr, diver_y), DIVER_SPAWN_SPEED),
        lambda: (divers, d_spawn_timer),
    )

    # Resolve player action
    f_bullets, shot_timer, sub_x, sub_y, sub_or = _resolve_action(
        action, shot_timer, f_bullets, sub_x, sub_y, sub_or
    )

    # Update friendly Bullets
    f_bullets, e_subs, e_fish, r = _update_friendly_bullets(
        f_bullets, e_subs, e_fish, r
    )

    # Update divers
    divers, diver_count = _update_divers(divers, diver_count, sub_x, sub_y)

    # Update enemy subs
    f_bullets, e_subs, e_bullets, terminal, r = _update_enemy_subs(
        f_bullets, e_subs, e_bullets, sub_x, sub_y, move_speed, terminal, r
    )

    # Update enemy bullets
    e_bullets, terminal = _update_enemy_bullets(
        e_bullets, sub_x, sub_y, terminal
    )

    # Update enemy fish
    f_bullets, e_fish, terminal, r = _update_enemy_fish(
        f_bullets, e_fish, sub_x, sub_y, move_speed, terminal, r
    )

    # Update various timers
    e_spawn_timer = lax.cond(
        e_spawn_timer > 0, lambda: e_spawn_timer - 1, lambda: e_spawn_timer
    )
    d_spawn_timer = lax.cond(
        d_spawn_timer, lambda: d_spawn_timer - 1, lambda: d_spawn_timer
    )
    shot_timer = lax.cond(
        shot_timer > 0, lambda: shot_timer - 1, lambda: shot_timer
    )
    terminal |= oxygen <= 0  # rsr-fix: original `if self.oxygen <= 0` (pgx: < 0, one step late)
    tmp = surface
    oxygen = lax.cond(sub_y > 0, lambda: oxygen - 1, lambda: oxygen)
    surface = lax.cond(sub_y > 0, lambda: FALSE, lambda: surface)
    terminal = lax.cond(
        (sub_y <= 0) & ~tmp & (diver_count == 0),
        lambda: TRUE,
        lambda: terminal,
    )
    surface |= (sub_y <= 0) & ~tmp & (diver_count != 0)
    _r, oxygen, diver_count, move_speed, e_spawn_speed, ramp_index = lax.cond(
        (sub_y <= 0) & ~tmp & (diver_count != 0),
        lambda: _surface(
            diver_count, oxygen, e_spawn_speed, move_speed, ramping, ramp_index
        ),
        lambda: (
            jnp.int32(0),
            oxygen,
            diver_count,
            move_speed,
            e_spawn_speed,
            ramp_index,
        ),
    )
    r += _r

    state = state.replace(  # type: ignore
        _oxygen=oxygen,
        _diver_count=diver_count,
        _sub_x=sub_x,
        _sub_y=sub_y,
        _sub_or=sub_or,
        _f_bullets=f_bullets,
        _e_bullets=e_bullets,
        _e_fish=e_fish,
        _e_subs=e_subs,
        _divers=divers,
        _e_spawn_speed=e_spawn_speed,
        _e_spawn_timer=e_spawn_timer,
        _d_spawn_timer=d_spawn_timer,
        _move_speed=move_speed,
        _ramp_index=ramp_index,
        _shot_timer=shot_timer,
        _surface=surface,
        _terminal=terminal,
        _last_action=action,
        rewards=r[jnp.newaxis],
        terminated=terminal,
    )
    return state


def find_ix(arr):
    # rsr-fix: first empty row (all -1); pgx tested x == -1, which also matches a bullet fired at x = -1 by a sub that
    # left the screen this step
    return jnp.all(arr == -1, axis=1).argmax()


def _resolve_action(action, shot_timer, f_bullets, sub_x, sub_y, sub_or):
    f_bullets, shot_timer = lax.cond(
        (action == 5) & (shot_timer == 0),
        lambda: (
            f_bullets.at[find_ix(f_bullets)].set(
                jnp.int32([sub_x, sub_y, sub_or])
            ),
            SHOT_COOL_DOWN,
        ),
        lambda: (f_bullets, shot_timer),
    )
    sub_x, sub_or = lax.cond(
        action == 1,
        lambda: (lax.max(ZERO, sub_x - 1), FALSE),
        lambda: (sub_x, sub_or),
    )
    sub_x, sub_or = lax.cond(
        action == 3,
        lambda: (lax.min(NINE, sub_x + 1), TRUE),
        lambda: (sub_x, sub_or),
    )
    sub_y = lax.cond(
        action == 2, lambda: lax.max(ZERO, sub_y - 1), lambda: sub_y
    )
    sub_y = lax.cond(
        action == 4, lambda: lax.min(jnp.int32(8), sub_y + 1), lambda: sub_y
    )
    return f_bullets, shot_timer, sub_x, sub_y, sub_or


def _update_by_f_bullets_hit(j, _f_bullets, e):
    is_hit = (_f_bullets[j, 0] == e[:, 0]) & (_f_bullets[j, 1] == e[:, 1])
    k = jnp.argmax(is_hit)
    k = jax.lax.select(jnp.sum(is_hit) == 0, e.shape[0], k)  # rsr-fix: capacity
    # k = lax.while_loop(
    #     lambda i: ~hit[i] & (i < 25),
    #     lambda i: i + 1,
    #     0,
    # )
    _f_bullets, e, removed = lax.cond(
        k < e.shape[0],
        lambda: (_remove_i(_f_bullets, j), _remove_i(e, k), TRUE),
        lambda: (_f_bullets, e, FALSE),
    )
    return _f_bullets, e, removed


def _update_friendly_bullets(f_bullets, e_subs, e_fish, r):
    def _remove(j, _f_bullets, _e_subs, _e_fish, _r):
        _f_bullets, _e_fish, fish_removed = _update_by_f_bullets_hit(
            j, _f_bullets, _e_fish
        )
        _r += fish_removed
        _f_bullets, _e_subs, sub_removed = lax.cond(
            fish_removed,
            lambda: (_f_bullets, _e_subs, FALSE),
            lambda: _update_by_f_bullets_hit(j, _f_bullets, _e_subs),
        )
        _r += sub_removed
        return _f_bullets, _e_subs, _e_fish, _r

    def _update_each(i, x):
        _f_bullets, _e_subs, _e_fish, _r = x
        j = 5 - i - 1
        is_filled = _is_filled(_f_bullets[j])
        _f_bullets = lax.cond(
            is_filled,
            lambda: _f_bullets.at[j, 0].add(
                lax.cond(_f_bullets[j, 2], lambda: 1, lambda: -1)
            ),
            lambda: _f_bullets,
        )
        _f_bullets, _e_subs, _e_fish, _r = lax.cond(
            is_filled,
            lambda: lax.cond(
                _is_out(_f_bullets[j]),
                lambda: (_remove_i(_f_bullets, j), _e_subs, _e_fish, _r),
                lambda: _remove(j, _f_bullets, _e_subs, _e_fish, _r),
            ),
            lambda: (_f_bullets, _e_subs, _e_fish, _r),
        )
        return _f_bullets, _e_subs, _e_fish, _r

    f_bullets, e_subs, e_fish, r = lax.fori_loop(
        0, 5, _update_each, (f_bullets, e_subs, e_fish, r)
    )
    return f_bullets, e_subs, e_fish, r


def _is_hit(row, x, y):
    return (row[0] == x) & (row[1] == y)


def _is_out(row):
    return (row[0] < 0) | (row[0] > 9)


def _is_filled(row):
    return jnp.any(row != -1)


def _update_divers(divers, diver_count, sub_x, sub_y):
    def _update_by_move(_divers, _diver_count, j):
        _divers = _divers.at[j, 3].set(DIVER_MOVE_INTERVAL)
        _divers = _divers.at[j, 0].add(
            lax.cond(_divers[j, 2], lambda: 1, lambda: -1)
        )
        _divers, _diver_count = lax.cond(
            _is_out(_divers[j]),
            lambda: (_remove_i(_divers, j), _diver_count),
            lambda: lax.cond(
                _is_hit(_divers[j], sub_x, sub_y) & (_diver_count < 6),
                lambda: (_remove_i(_divers, j), _diver_count + 1),
                lambda: (_divers, _diver_count),
            ),
        )
        return _divers, _diver_count

    def _update_each(i, x):
        _divers, _diver_count = x
        j = 5 - i - 1
        return lax.cond(
            _is_filled(_divers[j]),
            lambda: lax.cond(
                _is_hit(_divers[j], sub_x, sub_y) & (_diver_count < 6),
                lambda: (_remove_i(_divers, j), _diver_count + 1),
                lambda: lax.cond(
                    _divers[j, 3] == 0,
                    lambda: _update_by_move(_divers, _diver_count, j),
                    lambda: (_divers.at[j, 3].add(-1), _diver_count),
                ),
            ),
            lambda: (_divers, _diver_count),
        )

    divers, diver_count = lax.fori_loop(
        0, 5, _update_each, (divers, diver_count)
    )

    return divers, diver_count


def _update_enemy_subs(
    f_bullets, e_subs, e_bullets, sub_x, sub_y, move_speed, terminal, r
):
    # rsr-fix: rewritten. As in the original, a sub that leaves the screen or is hit by a friendly bullet in this
    # step still runs its shooting code afterwards (the original keeps using the removed list element), so it can
    # fire a bullet from its (moved) position; pgx skipped shooting for removed subs.
    def _update_each_filled(j, x):
        _f_bullets, _e_subs, _e_bullets, _terminal, _r = x
        row = _e_subs[j]
        _terminal |= _is_hit(row, sub_x, sub_y)
        moving = row[3] == 0
        moved = row.at[3].set(move_speed).at[0].add(jnp.where(row[2] == 1, 1, -1))
        row = jnp.where(moving, moved, row.at[3].add(-1))
        is_out = moving & _is_out(row)
        is_hit = moving & ~is_out & _is_hit(row, sub_x, sub_y)
        _terminal |= is_hit
        # first friendly bullet on the sub's cell (only checked after a move that stays on screen and misses the player)
        bhit = (row[0] == _f_bullets[:, 0]) & (row[1] == _f_bullets[:, 1])
        killed = moving & ~is_out & ~is_hit & bhit.any()
        _f_bullets = lax.cond(killed, lambda: _remove_i(_f_bullets, jnp.argmax(bhit)), lambda: _f_bullets)
        _r += killed
        # shooting (also for a removed sub)
        timer_zero = row[4] == 0
        _e_bullets = lax.cond(
            timer_zero,
            lambda: _e_bullets.at[find_ix(_e_bullets)].set(row[:3]),
            lambda: _e_bullets,
        )
        row = row.at[4].set(jnp.where(timer_zero, ENEMY_SHOT_INTERVAL, row[4] - 1))
        removed = is_out | killed
        _e_subs = lax.cond(removed, lambda: _remove_i(_e_subs, j), lambda: _e_subs.at[j].set(row))
        return _f_bullets, _e_subs, _e_bullets, _terminal, _r

    def _update_each(i, x):
        j = n - i - 1
        return lax.cond(
            _is_filled(x[1][j]), lambda: (_update_each_filled(j, x)), lambda: x
        )

    n = _n_filled(e_subs)  # rows are kept compact (append at the first empty row, _remove_i shifts down)
    f_bullets, e_subs, e_bullets, terminal, r = lax.fori_loop(
        0, n, _update_each, (f_bullets, e_subs, e_bullets, terminal, r)
    )

    return f_bullets, e_subs, e_bullets, terminal, r


def _remove_i(arr, i):
    mask = jnp.tile(jnp.arange(arr.shape[0]) < i, (arr.shape[1], 1)).T
    rolled = jnp.roll(arr, -1, axis=0)
    return jnp.where(mask, arr, rolled).at[-1, :].set(-1)


def _update_enemy_bullets(e_bullets, sub_x, sub_y, terminal):
    # rsr-fix: rewritten. pgx's out-of-bounds test was `(x < 0) & (y > 9)`, so bullets that left the screen were never
    # removed: they kept moving, showed up again in the observation through negative-index wrap-around, and filled
    # the buffer. Original: hit check, move, remove if off screen, else hit check again.
    valid = jnp.any(e_bullets != -1, axis=1)
    hit = (e_bullets[:, 0] == sub_x) & (e_bullets[:, 1] == sub_y)
    terminal |= (valid & hit).any()
    e_bullets = jnp.where(valid[:, None], e_bullets.at[:, 0].add(jnp.where(e_bullets[:, 2] == 1, 1, -1)), e_bullets)
    out = valid & ((e_bullets[:, 0] < 0) | (e_bullets[:, 0] > 9))
    hit = (e_bullets[:, 0] == sub_x) & (e_bullets[:, 1] == sub_y)
    terminal |= (valid & ~out & hit).any()
    return _compact(e_bullets, valid & ~out), terminal


def _n_filled(arr):
    """rsr-fix: number of filled rows. The entity arrays are compact, so a reversed loop over rows n-1..0 visits exactly
    the entities, in the original's reversed list order (keeps the larger capacities cheap)."""
    return jnp.sum(jnp.any(arr != -1, axis=1)).astype(jnp.int32)


def _compact(arr, keep):
    """Rows with keep=True moved to the front in their original order; the rest set to -1 (rsr-fix helper)."""
    idx = jnp.argsort(~keep, stable=True)
    arr = arr[idx]
    return jnp.where((jnp.arange(arr.shape[0]) < keep.sum())[:, None], arr, -1)


def _update_by_hit(j, _f_bullets, e):
    is_hit = (e[j, 0] == _f_bullets[:, 0]) & (e[j, 1] == _f_bullets[:, 1])
    k = jnp.argmax(is_hit)
    k = jax.lax.select(jnp.sum(is_hit) == 0, 5, k)
    # k = lax.while_loop(
    #     lambda i: ~_is_hit(e[j], _f_bullets[i, 0], _f_bullets[i, 1]) & (i < 5),
    #     lambda i: i + 1,
    #     0,
    # )
    _f_bullets, e, removed = lax.cond(
        k < 5,
        lambda: (_remove_i(_f_bullets, k), _remove_i(e, j), TRUE),
        lambda: (_f_bullets, e, FALSE),
    )
    return _f_bullets, e, removed


def _update_enemy_fish(
    f_bullets, e_fish, sub_x, sub_y, move_speed, terminal, r
):
    def _update_by_hit_fish(j, _f_bullets, e, _terminal, _r):
        _f_bullets, e, removed = _update_by_hit(j, _f_bullets, e)
        return _f_bullets, e, _terminal, _r + removed

    def _update_fish(j, _f_bullets, _e_fish, _terminal, _r):
        _e_fish = _e_fish.at[j, 3].set(move_speed)
        _e_fish = _e_fish.at[j, 0].add(
            lax.cond(_e_fish[j, 2], lambda: 1, lambda: -1)
        )
        _f_bullets, _e_fish, _terminal, _r = lax.cond(
            _is_out(_e_fish[j]),
            lambda: (_f_bullets, _remove_i(_e_fish, j), _terminal, _r),
            lambda: lax.cond(
                _is_hit(_e_fish[j], sub_x, sub_y),
                lambda: (_f_bullets, _e_fish, TRUE, _r),
                lambda: _update_by_hit_fish(
                    j, _f_bullets, _e_fish, _terminal, _r
                ),
            ),
        )
        return _f_bullets, _e_fish, _terminal, _r

    def _update_each(i, x):
        j = n - i - 1  # rsr-fix: loop over the filled rows only (was all 25)
        _f_bullets, _e_fish, _terminal, _r = x
        _terminal |= _is_hit(_e_fish[j], sub_x, sub_y)
        _f_bullets, _e_fish, _terminal, _r = lax.cond(
            _is_filled(_e_fish[j]),
            lambda: lax.cond(
                _e_fish[j, 3] == 0,
                lambda: _update_fish(j, _f_bullets, _e_fish, _terminal, _r),
                lambda: (_f_bullets, _e_fish.at[j, 3].add(-1), _terminal, _r),
            ),
            lambda: (_f_bullets, _e_fish, _terminal, _r),
        )
        return _f_bullets, _e_fish, _terminal, _r

    n = _n_filled(e_fish)
    f_bullets, e_fish, terminal, r = lax.fori_loop(
        0, n, _update_each, (f_bullets, e_fish, terminal, r)
    )

    return f_bullets, e_fish, terminal, r


# Called when player hits surface (top row) if they have no divers, this ends the game,
# if they have 6 divers this gives reward proportional to the remaining oxygen and restores full oxygen
# otherwise this reduces the number of divers and restores full oxygen
def _surface(
    diver_count, oxygen, e_spawn_speed, move_speed, ramping, ramp_index
):
    diver_count, r = lax.cond(
        diver_count == 6,
        lambda: (ZERO, oxygen * 10 // MAX_OXYGEN),
        lambda: (diver_count, jnp.int32(0)),
    )
    oxygen = MAX_OXYGEN
    diver_count -= 1
    ramp_update = ramping & ((e_spawn_speed > 1) | (move_speed > 2))
    # rsr-fix: the original tests ramp_index % 2 before incrementing ramp_index (pgx tested it after: opposite parity)
    move_speed = lax.cond(
        ramp_update & ((move_speed > 2) & (ramp_index % 2 == 1)),
        lambda: move_speed - 1,
        lambda: move_speed,
    )
    ramp_index = lax.cond(
        ramp_update, lambda: ramp_index + 1, lambda: ramp_index
    )
    e_spawn_speed = lax.cond(
        ramp_update & (e_spawn_speed > 1),
        lambda: e_spawn_speed - 1,
        lambda: e_spawn_speed,
    )
    return r, oxygen, diver_count, move_speed, e_spawn_speed, ramp_index


# Spawn an enemy fish or submarine in random row and random direction,
# if the resulting row and direction would lead to a collision, do nothing instead
def _spawn_enemy(e_subs, e_fish, move_speed, enemy_lr, is_sub, enemy_y):
    x = lax.cond(enemy_lr, lambda: ZERO, lambda: NINE)
    has_collision = (
        (e_subs[:, 1] == enemy_y) & (e_subs[:, 2] != enemy_lr)
    ).sum() > 0
    has_collision |= (
        (e_fish[:, 1] == enemy_y) & (e_fish[:, 2] != enemy_lr)
    ).sum() > 0
    return lax.cond(
        has_collision,
        lambda: (e_subs, e_fish),
        lambda: lax.cond(
            is_sub,
            lambda: (
                e_subs.at[find_ix(e_subs)].set(
                    jnp.int32(
                        [
                            x,
                            enemy_y,
                            enemy_lr,
                            move_speed,
                            ENEMY_SHOT_INTERVAL,
                        ]
                    )
                ),
                e_fish,
            ),
            lambda: (
                e_subs,
                e_fish.at[find_ix(e_fish)].set(
                    jnp.int32([x, enemy_y, enemy_lr, move_speed])
                ),
            ),
        ),
    )


# Spawn a diver in random row with random direction
def _spawn_diver(divers, diver_lr, diver_y):
    x = lax.cond(diver_lr, lambda: ZERO, lambda: NINE)
    ix = find_ix(divers)
    divers = divers.at[ix].set(
        jnp.array([x, diver_y, diver_lr, DIVER_MOVE_INTERVAL], dtype=jnp.int32)
    )
    return divers


def _observe(state: State) -> Array:
    obs = jnp.zeros((11, 11, 10), dtype=jnp.bool_)
    obs = obs.at[state._sub_y, state._sub_x, 0].set(TRUE)
    back_x = lax.cond(
        state._sub_or, lambda: state._sub_x - 1, lambda: state._sub_x + 1
    )
    obs = obs.at[state._sub_y, back_x, 1].set(TRUE)
    # rsr-fix: MinAtar 1.0.15 uses max(0, oxygen) * 10 // max_oxygen (pgx's "hotfix" drew 9 cells for oxygen < 0)
    oxygen_guage = jnp.maximum(state._oxygen, 0) * 10 // MAX_OXYGEN
    obs = obs.at[9, :, 7].set(
        jnp.where(jnp.arange(11) < oxygen_guage, TRUE, obs[9, :, 7])
    )
    mask = (9 - state._diver_count <= jnp.arange(11)) & (jnp.arange(11) < 9)
    obs = obs.at[9, :, 8].set(jnp.where(mask, TRUE, obs[9, :, 8]))
    obs = obs.at[state._f_bullets[:, 1], state._f_bullets[:, 0], 2].set(TRUE)
    obs = obs.at[state._e_bullets[:, 1], state._e_bullets[:, 0], 4].set(TRUE)

    obs = obs.at[state._e_fish[:, 1], state._e_fish[:, 0], 5].set(TRUE)
    back_x = (
        state._e_fish[:, 0]
        + jnp.array([1, -1], dtype=jnp.int32)[state._e_fish[:, 2]]
    )
    obs = obs.at[state._e_fish[:, 1], back_x, 3].set(TRUE)

    obs = obs.at[state._e_subs[:, 1], state._e_subs[:, 0], 6].set(TRUE)
    back_x = (
        state._e_subs[:, 0]
        + jnp.array([1, -1], dtype=jnp.int32)[state._e_subs[:, 2]]
    )
    obs = obs.at[state._e_subs[:, 1], back_x, 3].set(TRUE)

    obs = obs.at[state._divers[:, 1], state._divers[:, 0], 9].set(TRUE)
    back_x = (
        state._divers[:, 0]
        + jnp.array([1, -1], dtype=jnp.int32)[state._divers[:, 2]]
    )
    obs = obs.at[state._divers[:, 1], back_x, 3].set(TRUE)

    return obs[:10, :10, :]
