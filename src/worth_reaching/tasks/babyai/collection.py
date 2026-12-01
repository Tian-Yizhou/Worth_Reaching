"""Collect BabyAI demonstrations with the BabyAI bot and movement noise.

The bot runs in advising mode: at each step it is told the action actually taken, and
with probability `noise` that action is a random turn or forward step instead of its
own. Episodes run until the mission succeeds or the level's action limit. Training
resets use their own seed range, disjoint from development and test resets.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from worth_reaching.data.archives import write_state_archive
from worth_reaching.tasks.babyai.environment import ACTIONS, SEED_BASE, BabyAI

MOVES = 3
"""Turn left, turn right and forward: noise that keeps the bot's plan valid."""


def demonstrate(level: str, seed: int, noise: float):
    from minigrid.utils.baby_ai_bot import BabyAIBot

    env = BabyAI(level)
    rng = np.random.default_rng([seed, 11])
    observations = [env.reset(seed)]
    bot, actions, taken = BabyAIBot(env.native), [], None
    for _ in range(env.action_limit):
        action = int(bot.replan(taken))
        if rng.random() < noise:
            action = int(rng.integers(MOVES))
        step = env.step(action)
        taken = action
        observations.append(step.observation)
        actions.append(action)
        if step.terminated or step.truncated:
            break
    return np.stack(observations), np.asarray(actions), step.success


def _chunk(args):
    level, seeds, noise = args
    return [demonstrate(level, seed, noise) for seed in seeds]


def collect(
    level: str, out: Path, episodes: int, *, noise: float = 0.25, workers: int = 8
) -> dict:
    seeds = np.arange(SEED_BASE["train"], SEED_BASE["train"] + episodes)
    if seeds[-1] >= SEED_BASE["dev"]:
        raise ValueError("Training resets would overlap the development resets")
    chunks = [(level, part.tolist(), noise) for part in np.array_split(seeds, workers)]
    with ProcessPoolExecutor(workers) as pool:
        results = [row for part in pool.map(_chunk, chunks) for row in part]
    successes = np.array([success for *_, success in results])
    summary = write_state_archive(
        out / "train.npz",
        [(states, actions) for states, actions, _ in results],
        ACTIONS,
        seeds=seeds,
        successes=successes,
    )
    summary |= {
        "level": BabyAI(level).level,
        "noise": noise,
        "success": float(successes.mean()),
        "mean_length": float(np.mean([len(a) for _, a, _ in results])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    level, out, episodes = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    print(collect(level, out, episodes))
