# Boxing submission and checkpoint selection

The submitted policy is [the shared Double-Dueling DQN](../sample_agent/policy_weights.pt) from the episode 135 self-play run. The exported state dict contains 12 tensor storages. Each matched the corresponding policy data in both the best and latest checkpoints from that run by SHA-256. The export contains the policy parameters, while the training checkpoints also stored the optimizer and training state.

| File | SHA-256 |
| --- | --- |
| `sample_agent/policy_weights.pt` | `a9bed9735be8b4b3d7befed713286315396e726d44c1a688653b27b255b8d469` |
| `official_champion_selfplay_ep135_best.pt` | `311f0247a0a7a2fba3102390f6d938b5b0ab9a0afabf01acbc884dcd70cf8389` |
| `official_champion_selfplay_ep135_latest.pt` | `e7143612ae1dcbb0cd7208463e8de1d8b660732c4703264471df119b9bd6c766` |

## Evaluation

The [training excerpt](official_champion_selfplay_ep135_training.csv) covers episodes 131–135. The [checkpoint evaluation](official_champion_selfplay_ep135_evaluation.csv) records the following means at 240,635 environment steps.

| Opponent | First role | Second role | Both roles |
| --- | ---: | ---: | ---: |
| Random | +1.0 | +22.0 | +11.5 |
| Frozen snapshot | +4.0 | 0.0 | +2.0 |

The selection score of 6.75 averages the two opponent means. The random-opponent standard deviation was 14.86, and the difference between roles was large. These are training-time screening results. The tournament agent also uses the [anti-stall controller](method.md#evaluation-time-anti-stall-controller).

## Export

The [training project](../../boxing-dqn/) provides the exporter. With a local checkpoint, run this from its directory. The output is a separate policy file for comparison with the submitted one.

```bash
python src/export_policy.py checkpoints/official_champion_selfplay_ep135_best.pt checkpoints/exported_policy.pt
```

The two source checkpoints are identified here for provenance. To repeat the evaluation, train a policy locally or supply a compatible checkpoint.
