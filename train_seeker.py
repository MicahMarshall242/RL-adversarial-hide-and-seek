"""
Train a seeker against the A* hider and save it to models/<algo>.pkl.

    python train.py qlearning --episodes 6000
    python train.py dqn       --episodes 6000        (needs PyTorch: pip install torch)
    python train.py ddqn      --episodes 6000        (Double DQN)
Then play against / watch it with   python play.py
"""
import argparse

import numpy as np

from astar import AStarHider
from gridworld import HIDER, SEEKER, GridConfig, HideSeekEnv
from seeker_algos import ALGOS, model_path


def run_episode(env, hider, seeker, train, seed=None):
    obs, _ = env.reset(seed=seed)
    hider.reset(); seeker.reset()
    while env.agents:
        a = seeker.train_act(obs[SEEKER]) if train else seeker.act(obs[SEEKER])
        obs, rew, _, _, info = env.step({HIDER: hider.act(obs[HIDER]), SEEKER: a})
        if train:
            seeker.observe(rew[SEEKER])
    if train:
        seeker.end_episode()
    return info[HIDER]["hider_lost"], env.t


def evaluate(env, hider, seeker, episodes=100):
    results = [run_episode(env, hider, seeker, False, seed=100_000 + e) for e in range(episodes)]
    return float(np.mean([r[0] for r in results]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("algo", choices=ALGOS)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--size", type=int, default=12, help="training grid size (the table also works on bigger grids)")
    ap.add_argument("--shaping", type=float, default=0.3, help="helper reward for closing in on a visible hider (0 = off)")
    ap.add_argument("--alpha", type=float, default=None, help="learning rate (default: 0.1 for qlearning, 0.001 for dqn / ddqn)")
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", type=int, default=500)
    args = ap.parse_args()

    cfg = GridConfig(size=args.size, max_steps=200, max_energy=40, energy_interval=10, shaping=args.shaping)
    env = HideSeekEnv(cfg)
    hider = AStarHider(env, seed=args.seed)
    seeker = ALGOS[args.algo](gamma=args.gamma, alpha=args.alpha, seed=args.seed)   # alpha=None -> the algorithm's own default

    wins = 0
    for ep in range(1, args.episodes + 1):
        wins += run_episode(env, hider, seeker, True)[0]
        if ep % args.report == 0:
            print(f"episode {ep:>6}: hider lost {wins / args.report:.2f}   epsilon {seeker.epsilon:.2f}   {seeker.size_info()}", flush=True)
            wins = 0
    seeker.save(model_path(args.algo))
    seeker.epsilon = 0.0
    print(f"saved {model_path(args.algo)}   greedy evaluation (100 new episodes): hider lost {evaluate(env, hider, seeker):.2f}")


if __name__ == "__main__":
    main()