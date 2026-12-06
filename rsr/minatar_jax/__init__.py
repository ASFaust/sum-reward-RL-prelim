"""MinAtar in JAX matching the original python MinAtar 1.0.15 (Young & Tian 2019), vendored from pgx 2.6.0 and fixed.

Settings (original defaults): 6 actions in the original order ['n','l','u','r','d','f'] (all legal), sticky_action_prob 0.1
(the previous *executed* action is repeated; it carries over across resets as in minatar.Environment, see
rsr/envs.py MinAtarFixedVecEnv), difficulty ramping on (asterix, seaquest, space_invaders; breakout and freeway have none),
no time limit except freeway's own 2500-frame termination (reported as terminal, as in the original).
Differences to pgx are marked "rsr-fix" in each game file.
"""
from importlib import import_module

GAMES = ["breakout", "asterix", "freeway", "seaquest", "space_invaders"]
_CLASSES = {"breakout": "MinAtarBreakout", "asterix": "MinAtarAsterix", "freeway": "MinAtarFreeway",
            "seaquest": "MinAtarSeaquest", "space_invaders": "MinAtarSpaceInvaders"}


def module(game):
    return import_module(f"{__name__}.{game}")


def make(game, sticky_action_prob=0.1):
    return getattr(module(game), _CLASSES[game])(sticky_action_prob=sticky_action_prob)
