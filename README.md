# AI and Computer Games

Course projects and practical work for the University of Eastern Finland course
**Artificial Intelligence for Computer Games**.

## Course Source

The practical setup follows the instructor-provided repository:

- [Hautamaki-lab/Summer-School-2026](https://github.com/Hautamaki-lab/Summer-School-2026)
- [MARL IQL/CQL Tutorial](https://github.com/Hautamaki-lab/Summer-School-2026/blob/main/MARL-IQL-CQL-Tutorial.md)
- [Farama Foundation/MPE2](https://github.com/Farama-Foundation/MPE2)

This is an independent course-work repository, not a fork of the instructor repository.

The tournament projects were completed as team coursework. Their component
READMEs and reports name the team members; this repository does not present the
team outputs as sole-authored work.

## Repository Layout

```text
ai-and-computer-games/
|-- projects/
|   |-- boxing-dqn/               Atari Boxing training project
|   |-- boxing-agent/             Final Boxing tournament agent
|   |-- combat-tank-agent/        Combat Tank training and final agent
|   `-- pommerman-agent/          Pommerman BC and PPO training project
|-- practicals/
|   `-- mpe2-simple-spread/       Random, IQL, and centralized Q-learning
|-- final-work/                   Cooperative MARL final assignment
|-- notes/                        Bilingual lecture notes and concept guides
|-- notebooks/                    Course notebooks
|-- materials/                    Local lecture PDFs and source material
`-- README.md
```

This repository tracks project code, bilingual lecture notes, course
notebooks, both tournament agents, and the team-authored Combat Tank report.
The repository includes selected evaluation summaries, training curves and team reports.
Raw course materials, intermediate checkpoints, full training logs, W&B runs and
third-party agents remain outside version control.

## Selected Outcomes

| Project | Published evidence | Scope |
| --- | --- | --- |
| [Atari Boxing](projects/boxing-agent) | Submitted checkpoint, inference package, method notes, and smoke tests; fourth place in the 2026 course tournament | Team coursework |
| [Atari Combat Tank](projects/combat-tank-agent) | Training and evaluation code, role-specialized submission weights, held-out score figures, and [final report](projects/combat-tank-agent/report/Ali0x01_combat_tank_report.pdf) | Team final project |

The commit history records how this public repository was assembled and
maintained, but it is not used as evidence of the internal division of work
within the teams.

## Projects

### Atari Boxing DQN

```bash
cd projects/boxing-dqn
pip install -r requirements.txt
python examples/boxing_random.py
python src/dqn_boxing.py --episodes 1 --max-steps 100
```

See [projects/boxing-dqn/README.md](projects/boxing-dqn/README.md) for training,
CUDA, and playback commands.

The exact submitted Boxing policy, trained checkpoint, method notes, and smoke
tests are preserved under
[projects/boxing-agent](projects/boxing-agent). This Double-Dueling DQN agent
placed fourth in the course tournament.

### Atari Combat Tank

The final project uses the unchanged instructor configuration with a visible
maze, no invisibility, and no billiard-style bullet rebounds. The repository
contains behavioral-cloning utilities, exploration and combat curricula,
official-pipeline PPO training, two-role evaluation, the final report, and the
role-specialized tournament submission:

```bash
cd projects/combat-tank-agent
pip install -r requirements.txt
python -m pytest -q
```

See [projects/combat-tank-agent/README.md](projects/combat-tank-agent/README.md)
for training and evaluation commands. The evaluator-compatible files are in
`projects/combat-tank-agent/submission/`.

### Pommerman FFA

The Pommerman extension uses the official Apache-2.0 Playground environment and
an original PyTorch pipeline: behavioral cloning from `SimpleAgent`, followed
by shared-policy PPO training across all four FFA spawn positions.

```bash
cd projects/pommerman-agent
bash scripts/setup_wsl.sh
bash scripts/train_quickstart.sh
```

See [projects/pommerman-agent/README.md](projects/pommerman-agent/README.md) for
environment compatibility, attribution, training, and evaluation details.

### MPE2 Simple Spread

```bash
cd practicals/mpe2-simple-spread
python spread_random.py
python spread_iql.py
python spread_cql.py
python spread_evaluate.py
python wandb_ver.py --algorithm iql --wandb-mode offline
python weave_ver.py --algorithm iql --episodes 5
```

In this practical, `CQL` means **Centralized Q-Learning**, not Conservative
Q-Learning. The optional W&B entry point tracks training metrics, evaluation
tables, configuration, system utilization, and model artifacts. The Weave entry
point traces the call tree and trajectories of trained-policy evaluations.

### Final Work

```bash
cd final-work/code
pip install -r requirements.txt
python central_q_learning.py --episodes 8000 --seeds 5 --output-dir ../results
```

The final-work implementation trains a centralized tabular Q-learning agent in
a cooperative two-agent gridworld and generates evaluation tables and plots.
See the [final report and per-seed results](final-work/README.md#results).

## Tested Environment

```text
Ubuntu via WSL
Python 3.12.13
PyTorch 2.13.0+cu126
CUDA 12.6
NVIDIA GeForce GTX 1650 Ti
MPE2 1.1.0
```
