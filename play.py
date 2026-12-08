"""
Hide & Seek: set hyperparameters in the terminal, then play.

    python play.py             # prompts for the hyperparameters (Enter = keep default)
    python play.py --defaults  # skip the prompts except grid size (always required)

Controls (pygame):  arrows / WASD = move,  SPACE = wait,  E = eat,  X = special,  F = fog on/off,  F11 = fullscreen/window,  R = new game,  ESC = quit
Controls (text):    w a s d = move,  (blank) = wait,  e = eat,  x = special,  f = fog on/off,  q = quit

SPECIAL is one action whose effect depends on your role: the hider places a trap, the seeker leaps.
Computer opponents can be built-in (astar / random) or any trained model in models/<role>_*.pkl.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

from agents import MODEL_DIR, SPECIAL_ABILITY, AgentBase
from training import make_opponent
from gridworld import (DOWN, EAT, HIDER, LEFT, RIGHT, SEEKER, SPECIAL, UP, WAIT, GridConfig, HideSeekEnv,
                       Observation, StepInfo)

if TYPE_CHECKING:
    import pygame


# --------------------------------------------------------------------------- terminal prompts
# The only player-set hyperparameters: (key, label, type, lo, hi, default, hint)
# Everything else (rewards, trap/ice/leap rules, view ranges, ...) stays at the GridConfig defaults.
MIN_SIZE, MAX_SIZE = 20, 100


class _Required:
    """Marker type for a prompt with no default: the player must type a value."""


REQUIRED = _Required()

PromptValue = int | float
PromptSpec = tuple[str, str, type[int] | type[float], float, float, PromptValue | _Required, str]

GROUPS: dict[str, list[PromptSpec]] = {
    "Grid": [
        ("size", "Grid size n (n x n), REQUIRED", int, MIN_SIZE, MAX_SIZE, REQUIRED, f"{MIN_SIZE}-{MAX_SIZE}; needs a big world to look right, e.g. 40"),
    ],
    "Energy": [
        ("max_energy", "Energy limit", int, 1, 100, 10, ""),
        ("energy_interval", "Energy interval (active steps until 1 energy is lost)", int, 1, 100, 10, "only moving/eating/special steps count; waiting is free"),
    ],
    "Terrain": [
        ("wall_density", "Wall density", float, 0, 1, 0.15, "fraction of cells that are walls, 0 to 1"),
        ("wall_glob", "Wall glob size", float, 0, 1, 0.5, "0 = scattered cells, 1 = big blobs"),
        ("ice_density", "Ice density", float, 0, 1, 0.10, "fraction of cells that are ice, 0 to 1"),
        ("ice_glob", "Ice glob size", float, 0, 1, 0.5, "0 = scattered, 1 = big patches"),
    ],
    "Food": [
        ("food_ratio", "Food supply (fraction of cells with food)", float, 0, 1, 0.05, "0.05 = 20 food cells on a 20x20 map"),
        ("food_respawn", "Food respawn interval (steps)", int, 1, 1000, 25, ""),
    ],
    "Special abilities": [
        ("special_hider", "Chance the hider has its special ability (trap) each episode", float, 0, 1, 1.0, "0 = never, 1 = always"),
        ("special_seeker", "Chance the seeker has its special ability (leap) each episode", float, 0, 1, 1.0, "0 = never, 1 = always"),
    ],
}


def ask(key: str, label: str, typ: type[int] | type[float], lo: float, hi: float,
        default: PromptValue | _Required, hint: str) -> PromptValue:
    """Prompt until valid. Enter keeps the default. Non-interactive input falls back to the default."""
    required = isinstance(default, _Required)
    prompt = f"  {label}" + ("" if required else f" [{default}]") + (f"  ({hint})" if hint else "") + ": "
    while True:
        try:
            raw = input(prompt).strip()
        except EOFError:
            if isinstance(default, _Required):
                sys.exit(f"\n{label.split(',')[0]} has no default: type a number between {lo} and {hi}.")
            return default
        if raw == "":
            if isinstance(default, _Required):
                print(f"    Required: enter a number between {lo} and {hi}.")
                continue
            return default
        try:
            val: PromptValue = typ(raw)
        except ValueError:
            print(f"    Enter a {'whole number' if typ is int else 'number'}.")
            continue
        if not lo <= val <= hi:
            print(f"    Must be between {lo} and {hi}.")
            continue
        return val


def collect_config(use_defaults: bool) -> GridConfig:
    # Any: the values are checked by ask() and their types are only known per key, so GridConfig checks them.
    vals: dict[str, Any] = {x[0]: x[5] for items in GROUPS.values() for x in items}
    if use_defaults:
        print("\nGrid size has no default (the world must be large):")
        vals["size"] = ask(*GROUPS["Grid"][0])
    else:
        print("\nSet the hyperparameters. Press Enter to keep the value in [brackets].")
        for name, items in GROUPS.items():
            print(f"\n-- {name} --")
            for it in items:
                vals[it[0]] = ask(*it)
    special = {HIDER: vals.pop("special_hider"), SEEKER: vals.pop("special_seeker")}
    return GridConfig(special_prob=special, **vals)


def choose_role() -> str:
    print("\nChoose how to play:")
    print("  1) Hider   - survive until time runs out")
    print("  2) Seeker  - catch the hider")
    print("  3) Watch   - computer agents play each other")
    while True:
        try:
            raw = input("Enter 1, 2 or 3 [1]: ").strip() or "1"
        except EOFError:
            raw = "1"
        if raw in ("1", "2", "3"):
            return {"1": HIDER, "2": SEEKER, "3": "watch"}[raw]
        print("  Please enter 1, 2 or 3.")

# Built-in computer opponents per role (the first one is the default).
BUILTIN_OPPONENTS: dict[str, list[str]] = {HIDER: ["astar", "random"], SEEKER: ["random", "astar"]}


def trained_models(role: str, directory: str = MODEL_DIR) -> list[str]:
    """Saved models for `role` (models/<role>_*.pkl)."""
    return sorted(glob.glob(os.path.join(directory, f"{role}_*.pkl")))


def choose_computer(role: str) -> str:
    """Pick the computer-controlled `role`: a built-in opponent or a trained model. Returns a make_opponent spec."""
    options = BUILTIN_OPPONENTS[role] + trained_models(role)
    print(f"\nComputer {role}:")
    for number, option in enumerate(options, 1):
        print(f"  {number}) {option}")
    if len(options) == len(BUILTIN_OPPONENTS[role]):
        print(f"  (no trained {role} models yet: python train.py agents/{role}s/<file>.py)")
    while True:
        try:
            raw = input(f"Type a name, number or model path [{options[0]}]: ").strip() or options[0]
        except EOFError:
            raw = options[0]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw.lower() in BUILTIN_OPPONENTS[role]:
            return raw.lower()
        if raw.endswith(".pkl") and os.path.exists(raw):
            return raw
        print(f"  Type one of the numbers 1-{len(options)}, a built-in name, or the path to a .pkl model.")


# --------------------------------------------------------------------------- game helpers
def make_agents(cfg: GridConfig, env: HideSeekEnv, seed: int | None = None, hider_kind: str = "astar",
                seeker_kind: str = "random") -> tuple[AgentBase, AgentBase]:
    """Computer agents for both roles. A kind is a built-in name (astar / random) or a model path;
    trained models play greedily (no exploring, no learning)."""
    seeker_seed = None if seed is None else seed + 1
    hider = make_opponent(hider_kind, role=HIDER, env=env, seed=seed)
    seeker = make_opponent(seeker_kind, role=SEEKER, env=env, seed=seeker_seed)
    for role, kind in ((HIDER, hider_kind), (SEEKER, seeker_kind)):
        if kind.endswith(".pkl"):
            print(f"Computer {role}: {kind}")
    return hider, seeker


def result_text(role: str, info: dict[str, StepInfo], rewards_total: dict[str, float]) -> str:
    outcome = info[HIDER]["outcome"]
    lost = info[HIDER]["hider_lost"]                     # hider caught or starved
    what = {"caught": "Seeker caught the hider.", "hider_starved": "Hider ran out of energy.",
            "seeker_starved": "Seeker ran out of energy.", "timeout": "Hider survived!"}[outcome]
    if role == "watch":
        won = what
    else:
        you_won = (not lost) if role == HIDER else lost
        won = ("You win! " if you_won else "You lose. ") + what
    return f"{won}  Return: " + ", ".join(f"{k} {v:+.2f}" for k, v in rewards_total.items())


def special_status(role: str, obs: dict[str, Observation], cfg: GridConfig) -> str:
    """One-line status of the player's SPECIAL action (trap for the hider, leap for the seeker)."""
    if role == "watch":
        return ""
    o = obs[role]
    ability = SPECIAL_ABILITY[role]
    if not o["special"]:
        return f"X {ability}: no ability this episode"
    if o["energy"] < cfg.special_cost:
        return f"X {ability}: need {cfg.special_cost} energy"
    if ability == "trap" and not o["can_trap"]:
        return "X trap: not on this cell"
    return f"X {ability}: READY (costs {cfg.special_cost})"


def caption_for(role: str, cfg: GridConfig, obs: dict[str, Observation] | None = None) -> str:
    if role == "watch":
        return "Watching the computer agents.  F = cycle view (full / hider / seeker),  ESC = quit"
    keys = f"{role.capitalize()}: arrows/WASD move, SPACE wait, E eat, X {SPECIAL_ABILITY[role]}, F fog"
    status = special_status(role, obs, cfg) if obs else ""
    return keys + ("   |   " + status if status else "")


# --------------------------------------------------------------------------- pygame game
def run_pygame(cfg: GridConfig, role: str, fps: int = 30,
               event_source: Callable[[], Iterable[pygame.event.Event]] | None = None, step_delay: float = 0.15,
               hider_kind: str = "astar", seeker_kind: str = "random") -> list[str]:
    import pygame
    env = HideSeekEnv(cfg, render_mode="human")
    env.show_both_energy = (role == "watch")
    env.auto_render = False                  # this loop draws every frame itself (with fog / caption)
    hider_ai, seeker_ai = make_agents(cfg, env, cfg.seed, hider_kind, seeker_kind)
    keymap: dict[int, int] = {pygame.K_LEFT: LEFT, pygame.K_a: LEFT, pygame.K_RIGHT: RIGHT, pygame.K_d: RIGHT,
              pygame.K_UP: UP, pygame.K_w: UP, pygame.K_DOWN: DOWN, pygame.K_s: DOWN,
              pygame.K_SPACE: WAIT, pygame.K_e: EAT, pygame.K_x: SPECIAL}
    get_events = event_source or pygame.event.get
    running = True
    results: list[str] = []
    fog_view: str | None = None          # full map by default; F limits the view (your agent's, or cycles in watch mode)

    while running:
        obs, _ = env.reset()
        hider_ai.reset(); seeker_ai.reset()
        totals = {HIDER: 0.0, SEEKER: 0.0}
        over: bool | None = False        # None = the player asked for a new game
        last_step, flash = 0.0, ""
        env.render(fog_for=fog_view, caption=caption_for(role, cfg, obs))
        clock = pygame.time.Clock()
        while running:
            human_action: int | None = None
            for ev in get_events():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                    running = False
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()
                elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_f:
                    if role == "watch":
                        fog_view = {None: HIDER, HIDER: SEEKER, SEEKER: None}[fog_view]
                    else:
                        fog_view = None if fog_view else role
                elif ev.type == pygame.KEYDOWN and over and ev.key == pygame.K_r:
                    over = None
                elif ev.type == pygame.KEYDOWN and not over and ev.key in keymap and role != "watch":
                    human_action = keymap[ev.key]
            if not running or over is None:
                break
            if not over:
                acts: dict[str, int] | None = None
                if role == "watch":
                    if time.time() - last_step >= step_delay:
                        acts = {HIDER: hider_ai.choose_action(obs[HIDER]), SEEKER: seeker_ai.choose_action(obs[SEEKER])}
                        last_step = time.time()
                elif human_action is not None:
                    acts = {role: human_action}
                    other = SEEKER if role == HIDER else HIDER
                    acts[other] = (seeker_ai if other == SEEKER else hider_ai).choose_action(obs[other])
                if acts:
                    obs, rew, term, trunc, info = env.step(acts)
                    flash = info[role]["note"] if role != "watch" else ""
                    for a in rew:
                        totals[a] += rew[a]
                    if not env.agents:
                        over = True
                        results.append(result_text(role, info, totals))
                        print(results[-1])
            cap = (results[-1] + "   R = play again, ESC = quit") if over else (flash or caption_for(role, cfg, obs))
            env.render(fog_for=None if over else fog_view, caption=cap)
            clock.tick(fps)
    env.close()
    return results


# --------------------------------------------------------------------------- text game (no pygame needed)
def run_text(cfg: GridConfig, role: str, inputs: Iterator[str] | None = None, hider_kind: str = "astar",
             seeker_kind: str = "random") -> list[str]:
    env = HideSeekEnv(cfg, render_mode="ansi")
    hider_ai, seeker_ai = make_agents(cfg, env, cfg.seed, hider_kind, seeker_kind)
    keymap: dict[str, int] = {"w": UP, "a": LEFT, "s": DOWN, "d": RIGHT, "": WAIT, "e": EAT, "x": SPECIAL}
    results: list[str] = []
    read: Callable[[], str] = inputs.__next__ if inputs else (lambda: input("move> ").strip().lower())
    fog_on = False
    while True:
        obs, _ = env.reset()
        hider_ai.reset(); seeker_ai.reset()
        totals = {HIDER: 0.0, SEEKER: 0.0}
        info: dict[str, StepInfo] = {}
        print(f"\nNew game. {caption_for(role, cfg).replace('arrows/WASD', 'WASD')}")
        while env.agents:
            print(f"\nt={env.t}/{cfg.max_steps}\n" + env.render_ascii(fog_for=role if (fog_on and role != "watch") else None))
            if role == "watch":
                acts = {HIDER: hider_ai.choose_action(obs[HIDER]), SEEKER: seeker_ai.choose_action(obs[SEEKER])}
                time.sleep(0.05)
            else:
                try:
                    key = read()
                except (EOFError, StopIteration):
                    return results
                if key == "q":
                    return results
                if key == "f":
                    fog_on = not fog_on
                    continue
                if key not in keymap:
                    print(f"  Use w a s d, e, x ({SPECIAL_ABILITY[role]}), f (fog), Enter (wait), or q.")
                    continue
                other = SEEKER if role == HIDER else HIDER
                acts = {role: keymap[key], other: (seeker_ai if other == SEEKER else hider_ai).choose_action(obs[other])}
            obs, rew, term, trunc, info = env.step(acts)
            if role != "watch" and info[role]["note"]:
                print("  " + info[role]["note"])
            for a in rew:
                totals[a] += rew[a]
        print("\n" + env.render_ascii())
        results.append(result_text(role, info, totals))
        print(results[-1])
        try:
            again = (read() if inputs else input("Play again? [y/N]: ")).strip().lower()
        except (EOFError, StopIteration):
            return results
        if not again.startswith("y"):
            return results


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Hide & Seek gridworld")
    ap.add_argument("--defaults", action="store_true", help="skip the hyperparameter prompts")
    ap.add_argument("--text", action="store_true", help="play in the terminal (no pygame needed)")
    args = ap.parse_args()

    print("=== Hide & Seek ===")
    try:
        cfg = collect_config(args.defaults)
        role = choose_role()
        # The computer controls every role the player doesn't (both roles when watching).
        hider_kind = choose_computer(HIDER) if role != HIDER else BUILTIN_OPPONENTS[HIDER][0]
        seeker_kind = choose_computer(SEEKER) if role != SEEKER else BUILTIN_OPPONENTS[SEEKER][0]
    except KeyboardInterrupt:
        print("\nBye.")
        return

    use_text = args.text
    if not use_text:
        try:
            import pygame  # noqa: F401
        except ImportError:
            print("\npygame is not installed, so playing in the terminal instead. (pip install pygame for the window.)")
            use_text = True
    try:
        if use_text:
            run_text(cfg, role, hider_kind=hider_kind, seeker_kind=seeker_kind)
        else:
            run_pygame(cfg, role, hider_kind=hider_kind, seeker_kind=seeker_kind)
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()