"""Collect Craftax-Classic demonstrations with the published PPO-RNN expert.

Each training world runs from its reset until the player dies or the action limit
passes, so demonstrations continue after the iron pickaxe and include deaths. World
seeds for training are disjoint from development and test worlds. JAX runs on CPU;
worlds are spread over processes.
"""

import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from worth_reaching.data.archives import write_state_archive

CHECKPOINT = Path("results/checkpoints/craftax-classic-ppo-rnn")


def _chunk(args):
    seeds, budget = args
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax

    from worth_reaching.tasks.craftax.environment import (
        SURVIVAL_TASK,
        CraftaxClassic,
        world_keys,
    )
    from worth_reaching.tasks.craftax.expert import CraftaxExpert

    env, expert = CraftaxClassic(budget, SURVIVAL_TASK), CraftaxExpert(CHECKPOINT)
    rows = []
    for seed in seeds:
        reset, transitions, _ = world_keys(seed)
        episode, act = env.reset(reset), expert.start(seed)
        observations, actions, crafted = [episode.observation], [], None
        for index in range(budget):
            action = act(episode.observation)
            step = episode.step(action, key=jax.random.fold_in(transitions, index))
            observations.append(step.observation)
            actions.append(action)
            if step.crafted_iron_pickaxe and crafted is None:
                crafted = index + 1
            if step.outcome is not None:
                break
        rows.append((np.stack(observations), np.asarray(actions), crafted))
        print(seed, len(actions), crafted, file=sys.stderr, flush=True)
    return rows


def collect(out: Path, episodes: int, *, budget: int = 1000, workers: int = 8):
    from worth_reaching.tasks.craftax.environment import ACTIONS, SEED_BASE

    seeds = np.arange(SEED_BASE["train"], SEED_BASE["train"] + episodes)
    if seeds[-1] >= SEED_BASE["dev"]:
        raise ValueError("Training worlds would overlap the development worlds")
    chunks = [(part.tolist(), budget) for part in np.array_split(seeds, workers)]
    # JAX does not survive a fork, so workers start fresh.
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=spawn) as pool:
        results = [row for part in pool.map(_chunk, chunks) for row in part]
    crafted = np.array([-1 if c is None else c for *_, c in results])
    summary = write_state_archive(
        out / "train.npz",
        [(states, actions) for states, actions, _ in results],
        ACTIONS,
        seeds=seeds,
        crafted=crafted,
    )
    summary |= {
        "budget": budget,
        "crafted": float((crafted > 0).mean()),
        "mean_craft_step": float(crafted[crafted > 0].mean())
        if (crafted > 0).any()
        else None,
        "mean_length": float(np.mean([len(a) for _, a, _ in results])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    out, episodes = Path(sys.argv[1]), int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    print(collect(out, episodes, workers=workers))
