"""Paired bootstrap for development interventions."""

from collections.abc import Callable

import numpy as np


def paired_stats(rows: list[dict], effects: Callable[[dict], dict]) -> dict:
    # Bootstrap whole matched starts within tasks, averaging eligible tasks equally.
    rng = np.random.default_rng(7019)
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(effects(row))
    result = {}
    for name in sorted({k for group in by_task.values() for d in group for k in d}):
        groups = [
            np.array([d[name] for d in group if name in d])
            for group in by_task.values()
        ]
        groups = [g for g in groups if g.size]
        count = sum(g.size for g in groups)
        mean = float(np.mean([g.mean() for g in groups]))
        interval = None
        if min(g.size for g in groups) > 1:
            means = [rng.choice(g, (2000, len(g))).mean(1) for g in groups]
            interval = np.quantile(np.mean(means, axis=0), [0.025, 0.975]).tolist()
        result[name] = dict(mean=mean, starts=count, tasks=len(groups), ci95=interval)
    return result
