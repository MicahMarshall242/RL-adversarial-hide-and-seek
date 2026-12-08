"""
Command-line trainer (run from the repository root).

    python train.py agents/hiders/qlearning_hider.py --opponent random --episodes 5000
    python train.py agents/seekers/dqn_seeker.py --opponent astar --param gamma=0.95 --param hidden=128
    python train.py agents/hiders/qlearning_hider.py --opponent models/seeker_dqn.pkl --env size=20
    python train.py --resume models/hider_qlearning.pkl --episodes 2000

AGENT_FILE          the file that defines the agent class (exactly one AgentBase subclass with a role)
--param KEY=VALUE   hyperparameter for the agent's constructor (gamma, alpha, epsilon, hidden, ...); repeatable.
                    With --resume, overrides the saved value.
--env KEY=VALUE     GridConfig field (size, max_steps, max_energy, ...); repeatable. Ignored with --resume,
                    which keeps the configuration the model was trained with.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import importlib
import inspect
import os
from typing import Any

from agents.AgentBase import AgentBase, load_agent
from training import OPPONENT_KINDS, make_opponent, train
from gridworld import SEEKER, GridConfig, HideSeekEnv


def parse_assignments(pairs: list[str]) -> dict[str, Any]:
    """["gamma=0.9", "hidden=128", "name=abc"] -> {"gamma": 0.9, "hidden": 128, "name": "abc"}.
    The values are typed as Any on purpose: they come from the command line, so their types are only
    known once the agent's (or GridConfig's) constructor receives them."""
    parsed: dict[str, Any] = {}
    for pair in pairs:
        key, separator, raw_value = pair.partition("=")
        if not separator or not key:
            raise SystemExit(f"expected KEY=VALUE, got {pair!r}")
        try:
            parsed[key.strip()] = ast.literal_eval(raw_value)
        except (ValueError, SyntaxError):
            parsed[key.strip()] = raw_value          # plain strings don't need quotes
    return parsed


def agent_class_from_file(path: str) -> type[AgentBase]:
    """Import agents/hiders/x.py as agents.hiders.x and return the AgentBase subclass defined in it."""
    module_name = os.path.splitext(os.path.normpath(path))[0].replace(os.sep, ".")
    module = importlib.import_module(module_name)
    classes = [cls for _, cls in inspect.getmembers(module, inspect.isclass)
               if issubclass(cls, AgentBase) and cls.__module__ == module_name
               and getattr(cls, "role", None) is not None]
    if len(classes) != 1:
        raise SystemExit(f"{path} must define exactly one AgentBase subclass with a role; found "
                         f"{[cls.__name__ for cls in classes] or 'none'}")
    return classes[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent_file", nargs="?", help="file defining the agent class, e.g. agents/hiders/dqn_hider.py")
    parser.add_argument("--resume", metavar="MODEL.pkl", help="continue training a saved model")
    parser.add_argument("--opponent", default=None,
                        help=f"one of {', '.join(OPPONENT_KINDS)} (default: astar vs a seeker, random vs a hider)")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0, help="seeds the learner, the opponent and the map stream")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    hyperparameters = parse_assignments(args.param)

    # --- The learner: a new one from its file, or a saved one to keep training ---
    learner: AgentBase
    if args.resume:
        learner = load_agent(args.resume, training=True, **hyperparameters)
        if args.env:
            print("note: --env is ignored with --resume (the model's own configuration is used)")
    elif args.agent_file:
        agent_class = agent_class_from_file(args.agent_file)
        config = GridConfig(**{**dataclasses.asdict(GridConfig(seed=args.seed)), **parse_assignments(args.env)})
        learner = agent_class(seed=args.seed, config=config, **hyperparameters)
    else:
        raise SystemExit("give the agent's file (e.g. agents/hiders/dqn_hider.py) or --resume MODEL.pkl")

    # --- The environment and the opponent ---
    env = HideSeekEnv(learner.config)
    opponent_spec = args.opponent or ("astar" if learner.role == SEEKER else "random")
    try:
        opponent = make_opponent(opponent_spec, role=learner.opponent_role, env=env, seed=args.seed + 1)
    except ValueError as error:
        raise SystemExit(f"error: {error}")

    train(learner, opponent, env, episodes=args.episodes, log_every=args.log_every, eval_every=args.eval_every,
          eval_episodes=args.eval_episodes)


if __name__ == "__main__":
    main()
