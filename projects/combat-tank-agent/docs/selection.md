# Combat Tank checkpoint selection and export

The [submission](../submission/) combines two PPO policies. The first role uses the exploration checkpoint after 200,000 cumulative steps. The second role uses the specialist after 275,000 steps. All ten tensor storages for each role in the exported weights matched the respective source policy data by SHA-256.

| File | SHA-256 |
| --- | --- |
| `submission/weights.pt` | `3b863d3feda04e82530c7190e1b4875cca4e015d91200ed7cc440cf72b40080c` |
| `official_pipeline_exploration_200000_steps.zip` | `d3468d66102b05d48740bd9fc65dc546b7fb5d09d1a92007f4989b9a290d65e7` |
| `official_pipeline_second_role_275000_steps.zip` | `e0ddcbc513a19859e2a1b08378773937572188d897ae85ac04e22b1e6415c504` |

## Screening results

[Final candidate screening](../scripts/evaluate_final_candidates.sh) used five games per setting with environment seeds 310826–310830. The frozen opponent was the 250,000-step shared self-play model. Scores use the official hit reward and are listed in game order.

| Role | Opponent | Scores | Mean |
| --- | --- | --- | ---: |
| `first_0` | Random | −1, 0, 0, +2, +1 | +0.40 |
| `first_0` | Frozen PPO | −1, +1, 0, 0, 0 | 0.00 |
| `second_0` | Random | +1, 0, −1, −2, −2 | −0.80 |
| `second_0` | Frozen PPO | 0, 0, +1, +4, +1 | +1.20 |

The [peer screening](../scripts/evaluate_final_candidates_peer.sh) used seeds 410826–410828. The selected policies scored +1, +1, +1 as `first_0` and +1, 0, +1 as `second_0`. These six games involved one peer. The [final report](../report/Ali0x01_combat_tank_report.pdf) discusses the variation between opponents and the limitations of these small samples.

## Recreating the export

Activate the CUDA environment described in the [setup instructions](../README.md#setup) and run these commands from the Combat Tank project directory. Each stage uses a checkpoint from the preceding run. Stochastic training can produce different weights.

```bash
bash scripts/train_official_pipeline.sh
bash scripts/train_official_exploration.sh
bash scripts/train_official_selfplay.sh
bash scripts/train_official_second_role.sh

first=checkpoints/official-pipeline-exploration/official_pipeline_exploration_200000_steps.zip
second=checkpoints/official-pipeline-second-role/official_pipeline_second_role_275000_steps.zip
python -m src.export_official_dual_submission \
  --first-model "$first" --second-model "$second" --output-directory artifacts/dual
python -m src.verify_official_dual_submission \
  --first-model "$first" --second-model "$second" --agent-directory artifacts/dual
```

[Overnight training](../scripts/overnight_official_13h.sh) continues from the shared self-play checkpoint. It trains two mixed-opponent policies and two role specialists. Run it before the [candidate comparisons](../scripts/evaluate_overnight_candidates.sh) or the full final screening. Peer screening also needs a locally supplied agent file.

```bash
bash scripts/overnight_official_13h.sh
bash scripts/evaluate_overnight_candidates.sh
bash scripts/evaluate_final_candidates.sh
bash scripts/evaluate_final_candidates_peer.sh /path/to/agent.py
```

The published agent can be evaluated directly with `python -m src.evaluate_official_submission --agent-directory submission`. Source checkpoints and peer agents are local inputs.
