# Working in Worth Reaching

**Project core, as stated by the maintainer**

> 如何让一个世界模型从无结构的玩耍轨迹中，自主学习任务的关键变化，并根据历史、当前状态、未来计划和最终目标，生成最有可能完成任务的中间过程。

Learn goal-conditioned masked trajectory completion and evaluate whole plans jointly. Preserve direct pursuit and useful detours as alternatives. Treat deletion as an evaluation tool. Keep the method independent of task-specific milestones, pairwise edge labels and products of local success scores.

Read [README.md](README.md), [PLAN.md](PLAN.md) and [CONTRIBUTING.md](CONTRIBUTING.md) at the start of work. On the server, read the local `docs/status.md` first: it summarizes the method, the code map, the current results, the runs kept in `results/` and the next steps. Consult the [architecture](docs/architecture.md) before changing interfaces and the team's local research protocol at `local-file/research_idea/research-protocol.md` before changing a baseline, training signal or metric.

Implement the smallest milestone that exercises the normal public entry point. Keep privileged simulator data on the evaluation side of the interface. Report which commands were run, what they established, and any checks that still require data or hardware. Use the branch and review workflow for significant changes and leave merges to the maintainer.

Run short experiments for smoke checks and preliminary results. Provide commands or scripts for long experiments so the maintainer can launch them in tmux. Keep trajectories, logs, checkpoints and summaries in the server checkout's Git-ignored `results/` directory.
