# Experimental environments

The paper uses two controlled discrete tasks to establish the claims, and two continuous-control tasks and two tokenized tasks to test them on standard benchmarks. OGBench Scene is the main benchmark and the only one where the full method, with state-space realization, runs so far. Other environments are deferred and have no runner in the repository. [Research plan](latent-subgoal-research.md) · [Priorities](../PLAN.md#paper-experiments-by-priority)

| Environment | Role and rationale | Adaptation or limitation |
| --- | --- | --- |
| Dependency grid | Ordered keys and gates with two switchable destinations from one start. Tests goal-dependent value, frozen energy and outcome selection, and later task depth. | Layout-disjoint splits and paired action slips. [Protocol](experiments.md#compare-ordered-targets-in-the-dependency-grid) |
| Budget routes | One terminal with several resource and gate routes whose value depends on the budget. Tests composition, budget-dependent choice and low-support routes. | One graph topology so far. A coverage sweep and new topologies are planned. [Protocol](experiments.md#compose-latent-goals-under-action-budgets) |
| D4RL Maze2D (maintained PointMaze) | Medium and Large test the option planner between direct tracking and a privileged shortest-path oracle, and support a controlled comparison with Diffuser and HIQL on the same environments, data, resets and budgets. | Farama's maintained versions differ from the original D4RL `v1` environments, so all methods run on the same versions. [Protocol](experiments.md#plan-with-latent-options-in-maze2d) |
| BabyAI KeyCorridorS3R3, BlockedUnlockPickup, KeyCorridorS6R3 | Tokenized egocentric views with discrete actions; each mission is a pickup behind locked doors whose keys must be found first. As in OGBench, the evaluator gives the bot's observation at mission success as the goal; success is the agent carrying that object. | Demonstrations from the BabyAI bot with 25% random moves. BossLevel was left out: its compound missions cannot be stated by one goal observation. [Protocol](experiments.md#plan-with-tokenized-observations-in-babyai-and-craftax) |
| Craftax-Classic Symbolic | Craft an iron pickaxe within 300 actions, from tokenized terrain, inventory and vitals; stochastic and lethal. The goal observation is the published PPO-RNN expert's observation when it crafts from the same world. | The expert crafts in 94% of worlds, by step 300 in 88%. Survival to the deadline is not a state to reach, so it is not part of the goal. [Protocol](experiments.md#plan-with-tokenized-observations-in-babyai-and-craftax) |
| OGBench Scene, all five tasks | The main benchmark, where the full method runs: abstract regions, state-space realization and online correction. Tasks 4 and 5 (cube placement and rearrangement, at most 11% and 3% for direct pursuit on the test split) test whether the planner finds useful intermediate goals, while Tasks 1 to 3 test whether it keeps direct execution's success when they are not needed. Published offline results (OGBench Table 2) make it the external comparison. | The GCIVL executor matches OGBench's published GCIVL; there is no privileged planner, so direct execution is the only bound. [Scene protocol](experiments.md#plan-with-latent-options-in-scene) |

## Deferred environments

These environments are candidates for follow-up work. Their earlier runners were removed. Retrieve them from Git history if a follow-up needs the collection or evaluation code.

| Environment | Role and rationale |
| --- | --- |
| OGBench Visual AntMaze | Compare with HDFlow's published Table 6 results. Report the visual inputs, goals, data and budget differences when citing published scores. [HDFlow](https://arxiv.org/html/2605.04525v1) |
| LIBERO-Long (LIBERO-10) | Visually grounded planning from a compound language goal, such as placing the yellow-and-white mug inside the microwave and closing its door. [LIBERO paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html) |

For matched OGBench evaluations, save the simulator start and the exact public goal from one reset, then give each arm the same saved goal. The local OGBench 1.1.5 smoke found that state AntMaze reproduced its starting and goal observations exactly, while visual AntMaze showed single-channel pixel differences on some resets.
