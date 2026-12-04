"""
Hide & Seek: set hyperparameters in the terminal, then play.

    python play.py             # prompts for the hyperparameters (Enter = keep default)
    python play.py --defaults  # skip the prompts except grid size (always required)

Controls (pygame):  arrows / WASD = move,  SPACE = wait,  E = eat,  T = trap,  L = leap,  F = fog on/off,  F11 = fullscreen/window,  R = new game,  ESC = quit
Controls (text):    w a s d = move,  (blank) = wait,  e = eat,  t = trap,  l = leap,  f = fog on/off,  q = quit
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from agents import ScriptedSeeker
from astar import AStarHider
from seeker_algos import ALGOS, load_seeker, model_path
from gridworld import (DOWN, EAT, HIDER, LEAP, LEFT, RIGHT, SEEKER, TRAP_ACT, UP, WAIT, GridConfig, HideSeekEnv)


# --------------------------------------------------------------------------- terminal prompts
# The only player-set hyperparameters: (key, label, type, lo, hi, default, hint)
# Everything else (rewards, trap/ice/leap rules, view ranges, ...) stays at the GridConfig defaults.
MIN_SIZE, MAX_SIZE = 30, 100
REQUIRED = object()          # marker: no default, the player must type a value

GROUPS = {
    "Grid": [
        ("size", "Grid size n (n x n), REQUIRED", int, MIN_SIZE, MAX_SIZE, REQUIRED, f"{MIN_SIZE}-{MAX_SIZE}; needs a big world to look right, e.g. 40"),
    ],
    "Energy": [
        ("max_energy", "Energy limit", int, 1, 100, 10, ""),
        ("energy_interval", "Energy interval (active steps until 1 energy is lost)", int, 1, 100, 20, "only moving/eating/special steps count; waiting is free"),
    ],
    "Terrain": [
        ("wall_density", "Wall density", float, 0, 1, 0.15, "fraction of cells that are walls, 0 to 1"),
        ("wall_glob", "Wall glob size", float, 0, 1, 0.5, "0 = scattered cells, 1 = big blobs"),
        ("ice_density", "Ice density", float, 0, 1, 0.10, "fraction of cells that are ice, 0 to 1"),
        ("ice_glob", "Ice glob size", float, 0, 1, 0.5, "0 = scattered, 1 = big patches"),
    ],
    "Food": [
        ("n_food", "Food supply (cells with food)", int, 10, 500, 10, ""),
        ("food_respawn", "Food respawn interval (steps)", int, 1, 1000, 25, ""),
    ],
    "Special abilities": [
        ("special_hider", "Chance the hider has its special abilities (trap + leap) each episode", float, 0, 1, 1.0, "0 = never, 1 = always"),
        ("special_seeker", "Chance the seeker has its special abilities (trap + leap) each episode", float, 0, 1, 1.0, "0 = never, 1 = always"),
    ],
}


def ask(key, label, typ, lo, hi, default, hint):
    """Prompt until valid. Enter keeps the default. Non-interactive input falls back to the default."""
    required = default is REQUIRED
    shown = "auto" if default is None else default
    prompt = f"  {label}" + ("" if required else f" [{shown}]") + (f"  ({hint})" if hint else "") + ": "
    while True:
        try:
            raw = input(prompt).strip()
        except EOFError:
            if required:
                sys.exit(f"\n{label.split(',')[0]} has no default: type a number between {lo} and {hi}.")
            return default
        if raw == "":
            if required:
                print(f"    Required: enter a number between {lo} and {hi}.")
                continue
            return default
        try:
            val = typ(raw)
        except ValueError:
            print(f"    Enter a {'whole number' if typ is int else 'number'}.")
            continue
        if not lo <= val <= hi:
            print(f"    Must be between {lo} and {hi}.")
            continue
        return val


def collect_config(use_defaults: bool) -> GridConfig:
    vals = {x[0]: x[5] for items in GROUPS.values() for x in items}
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
    print("  3) Watch   - scripted agents play each other")
    while True:
        try:
            raw = input("Enter 1, 2 or 3 [1]: ").strip() or "1"
        except EOFError:
            raw = "1"
        if raw in ("1", "2", "3"):
            return {"1": HIDER, "2": SEEKER, "3": "watch"}[raw]
        print("  Please enter 1, 2 or 3.")

# Extra spellings accepted at the seeker prompt (the algorithm keys themselves come from seeker_algos.ALGOS).
SEEKER_ALIASES = {"qlearn": "qlearning", "ql": "qlearning", "q": "qlearning", "deepq": "dqn", "doubledqn": "ddqn", "double": "ddqn",
                  "script": "scripted", "default": "scripted"}


def choose_seeker() -> str:
    """Type which computer seeker to use (when you play as the hider, or watch): scripted or any algorithm in ALGOS."""
    keys = ["scripted", *ALGOS]                                   # scripted, qlearning, dqn, ddqn
    print("\nComputer seeker:")
    for i, k in enumerate(keys, 1):
        trained = k == "scripted" or os.path.exists(model_path(k))
        print(f"  {i}) {k}" + ("" if trained else f"   [no trained model yet: python train.py {k}]"))
    while True:
        try:
            raw = input(f"Type a name or number [{keys[0]}]: ").strip().lower() or keys[0]
        except EOFError:
            raw = keys[0]
        norm = raw.replace(" ", "").replace("-", "").replace("_", "")      # "Q-learning" / "monte carlo" -> qlearning / montecarlo
        kind = raw if raw in keys else SEEKER_ALIASES.get(norm, norm)
        if norm.isdigit() and 1 <= int(norm) <= len(keys):
            kind = keys[int(norm) - 1]
        if kind not in keys:
            print(f"  Type one of: {', '.join(keys)}  (or its number)")
        elif kind != "scripted" and not os.path.exists(model_path(kind)):
            print(f"  No trained model at {model_path(kind)}. Run: python3 train.py {kind}")
        else:
            return kind


def make_seeker(algo: str):
    """Return a seeker that plays using the trained algorithm: 'qlearning', 'dqn' or 'ddqn'."""
    if algo not in ALGOS:
        raise ValueError(f"unknown algorithm '{algo}', choose from {list(ALGOS)}")
    seeker = load_seeker(algo)        # reads models/<algo>.pkl, plays greedily (no random exploring)
    print(f"Using the {algo} seeker from {model_path(algo)} ({seeker.size_info()})")
    return seeker


# --------------------------------------------------------------------------- game helpers
def make_agents(cfg, env, seed=None, seeker_kind="scripted"):
    """Computer opponents: the A* hider, and the seeker (scripted, or a trained algorithm loaded from models/)."""
    if seeker_kind == "scripted":
        seeker = ScriptedSeeker(seed=None if seed is None else seed + 1, max_energy=cfg.max_energy,
                                special_cost=cfg.special_cost, leap_dist=cfg.leap_dist)
    else:
        seeker = make_seeker(seeker_kind)      # loads models/<seeker_kind>.pkl
    return AStarHider(env, seed=seed), seeker


def result_text(role, info, rewards_total):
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


def special_status(role, obs, cfg):
    """One-line status of the player's two special moves, shown in the caption."""
    if role == "watch":
        return ""
    o = obs[role]
    if not o["special"]:
        return "T trap / L leap: no abilities this episode"
    if o["energy"] < cfg.special_cost:
        return f"T trap / L leap: need {cfg.special_cost} energy"
    trap = "READY" if o["can_trap"] else "not on this cell"
    return f"T trap: {trap}   L leap: READY   (each costs {cfg.special_cost})"


def caption_for(role, cfg, obs=None):
    if role == "watch":
        return "Watching the computer agents.  F = cycle view (full / hider / seeker),  ESC = quit"
    keys = f"{role.capitalize()}: arrows/WASD move, SPACE wait, E eat, T trap, L leap, F fog"
    status = special_status(role, obs, cfg) if obs else ""
    return keys + ("   |   " + status if status else "")


# --------------------------------------------------------------------------- pygame game
def run_pygame(cfg: GridConfig, role: str, fps: int = 30, event_source=None, step_delay: float = 0.15, seeker_kind: str = "scripted"):
    import pygame
    env = HideSeekEnv(cfg, render_mode="human")
    env.show_both_energy = (role == "watch")
    env.auto_render = False                  # this loop draws every frame itself (with fog / caption)
    hider_ai, seeker_ai = make_agents(cfg, env, cfg.seed, seeker_kind)
    keymap = {pygame.K_LEFT: LEFT, pygame.K_a: LEFT, pygame.K_RIGHT: RIGHT, pygame.K_d: RIGHT,
              pygame.K_UP: UP, pygame.K_w: UP, pygame.K_DOWN: DOWN, pygame.K_s: DOWN,
              pygame.K_SPACE: WAIT, pygame.K_e: EAT, pygame.K_t: TRAP_ACT, pygame.K_l: LEAP}
    get_events = event_source or pygame.event.get
    clock, running = None, True
    results = []
    fog_view = None                      # full map by default; F limits the view (your agent's, or cycles in watch mode)

    while running:
        obs, _ = env.reset()
        hider_ai.reset(); seeker_ai.reset()
        totals = {HIDER: 0.0, SEEKER: 0.0}
        info, over, last_step, flash = None, False, 0.0, ""
        env.render(fog_for=fog_view, caption=caption_for(role, cfg, obs))
        clock = pygame.time.Clock()
        while running:
            human_action = None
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
                acts = None
                if role == "watch":
                    if time.time() - last_step >= step_delay:
                        acts = {HIDER: hider_ai.act(obs[HIDER]), SEEKER: seeker_ai.act(obs[SEEKER])}
                        last_step = time.time()
                elif human_action is not None:
                    acts = {role: human_action}
                    other = SEEKER if role == HIDER else HIDER
                    acts[other] = (seeker_ai if other == SEEKER else hider_ai).act(obs[other])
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
def run_text(cfg: GridConfig, role: str, inputs=None, seeker_kind: str = "scripted"):
    env = HideSeekEnv(cfg, render_mode="ansi")
    hider_ai, seeker_ai = make_agents(cfg, env, cfg.seed, seeker_kind)
    keymap = {"w": UP, "a": LEFT, "s": DOWN, "d": RIGHT, "": WAIT, "e": EAT, "t": TRAP_ACT, "l": LEAP}
    results, read = [], inputs.__next__ if inputs else (lambda: input("move> ").strip().lower())
    fog_on = False
    while True:
        obs, _ = env.reset()
        hider_ai.reset(); seeker_ai.reset()
        totals, info = {HIDER: 0.0, SEEKER: 0.0}, None
        print(f"\nNew game. {caption_for(role, cfg).replace('arrows/WASD', 'WASD')}")
        while env.agents:
            print(f"\nt={env.t}/{cfg.max_steps}\n" + env.render_ascii(fog_for=role if (fog_on and role != "watch") else None))
            if role == "watch":
                acts = {HIDER: hider_ai.act(obs[HIDER]), SEEKER: seeker_ai.act(obs[SEEKER])}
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
                    print("  Use w a s d, e, t (trap), l (leap), f (fog), Enter (wait), or q.")
                    continue
                other = SEEKER if role == HIDER else HIDER
                acts = {role: keymap[key], other: (seeker_ai if other == SEEKER else hider_ai).act(obs[other])}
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
def main():
    ap = argparse.ArgumentParser(description="Hide & Seek gridworld")
    ap.add_argument("--defaults", action="store_true", help="skip the hyperparameter prompts")
    ap.add_argument("--text", action="store_true", help="play in the terminal (no pygame needed)")
    args = ap.parse_args()

    print("=== Hide & Seek ===")
    try:
        cfg = collect_config(args.defaults)
        role = choose_role()
        seeker_kind = "scripted" if role == SEEKER else choose_seeker()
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
        (run_text if use_text else run_pygame)(cfg, role, seeker_kind=seeker_kind)
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()