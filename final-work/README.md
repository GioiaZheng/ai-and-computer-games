# Final Work: Central Q-Learning for a Cooperative MARL Game

This folder contains the extra/final work submission for the AI for Computer Games course.

The task is to train a central Q-learning "super brain" agent for a cooperative MARL game and report the results.

## Results

The greedy policy reached both targets in all 1,500 evaluation episodes across
five seeds. The mean episode lasted 5.27 steps, with a mean return of 10.296
and no collisions. Each seed used 8,000 training episodes and 300 evaluation
episodes in the same 5 × 5 grid with independently seeded starting positions.

[Final report](report/central_q_learning_report.pdf) · [Per-seed results](results/evaluation_summary.csv) · [Training curve](results/training_curve.png)

## Contents

```text
final-work/
|-- code/
|   |-- central_q_learning.py
|   `-- requirements.txt
|-- results/
|   |-- training_curve.png
|   |-- training_log.csv  (generated locally)
|   `-- evaluation_summary.csv
|-- report/
|   `-- central_q_learning_report.pdf
`-- README.md
```

## Run

```bash
cd final-work/code
python -m pip install -r requirements.txt
python central_q_learning.py --episodes 8000 --seeds 5 --output-dir ../results
python build_report.py
```

The script trains a tabular central Q-learning agent on a two-agent cooperative gridworld, evaluates greedy policies, and writes plots/tables to `results/`.

The training script writes the full episode log locally. The report builder reads the per-seed summary and training curve.
