# loraplusM

This directory implements LoRA plus compensation-module training for commonsense170k.

Methods:

- `lora`: official PEFT LoRA baseline.
- `static_random`: LoRA plus a fixed random set of original full-rank modules.
- `dynamic_random`: LoRA plus a random module set resampled every `selection_interval` optimizer steps.
- `alpha`: LoRA plus modules selected by a LoRA-only probe backward pass. The default alpha score uses normalized LoRA gradient pressure to find modules where the current adapter receives the largest update demand.

The implemented research path is the synchronous scheme: at each selection boundary, the current micro-batch is first used for one extra LoRA-only probe backward pass, then the selected original modules are trained together with LoRA for the next interval. The sequential two-pass scheme is not the default because it doubles training over each n-batch group.

The code only writes inside this directory. It reads the CoMoL datasets by absolute path in the provided scripts.

## Quick Commands

Run one single-GPU experiment on the cluster:

```bash
cd /mnt/petrelfs/caojie1/projects/loraplusM
METHOD=alpha srun -p sciverse_agent --job-name=test_df --ntasks-per-node=1 --cpus-per-task=24 --gres=gpu:1 bash task.sh
```

Run the three requested baselines sequentially:

```bash
cd /mnt/petrelfs/caojie1/projects/loraplusM
srun -p sciverse_agent --job-name=test_df --ntasks-per-node=1 --cpus-per-task=24 --gres=gpu:1 bash exps/commonsense170k/run_baselines.sh
```

Outputs contain:

- `adapter/`: PEFT LoRA adapter.
- `merged/`: full model after `merge_and_unload()`, including compensation-module weight updates.
- `selection_history.jsonl`: selected compensation modules per interval.
- `predictions/` and `acc_score.jsonl` after evaluation.
