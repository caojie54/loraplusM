# loraplusM

This project now implements parallel LoRA + selected-module training.

Supported methods:

- `lora`: PEFT LoRA only.
- `static_random`: sample one random set of base modules once, using a parameter budget of `compensation_ratio * total_model_params`, then train that fixed set for the full run.
- `dynamic_random`: resample the base-module set every `selection_interval` optimizer steps.

The ratio denominator is the full LLM parameter count, not the sum of candidate module parameters.

During module training, LoRA remains active in the forward pass, but the LoRA weights attached to the currently selected full-rank modules are frozen. LoRA weights on non-selected modules continue training. LoRA and module weights are updated from the same backward pass with separate optimizers and separate learning rates:

- `--learning_rate`: LoRA optimizer LR.
- `--module_learning_rate`: selected-module optimizer LR.
- `--lora_optimizer_dtype bf16|fp32`: normal AdamW on low-precision params or fp32 shadow AdamW for LoRA.
- `--module_optimizer_dtype bf16|fp32`: normal AdamW on low-precision params or fp32 shadow AdamW for selected modules.

`dynamic_random` rebuilds the module optimizer at every block boundary. The implementation also rebuilds the module optimizer when starting a new block for static runs, while reusing the same selected module names.

Natural reasoning 20k training, test, and evaluation are available through `task_natural_reasoning.sh`. Outputs include:

- `adapter/`: PEFT LoRA adapter.
- `merged/`: full model after merging LoRA into the updated base model.
- `selection_history.jsonl`: selected modules per block.
- `train_log.jsonl`, `train_metrics.json`, `trainable_params.json`: training logs and trainable-parameter accounting.
- `predictions/` and `natural_reasoning_acc_score.jsonl` after evaluation.

Example:

```bash
cd /mnt/petrelfs/caojie1/projects/loraplusM
METHOD=dynamic_random RANK=1 COMP_RATIO=0.02 SELECTION_INTERVAL=50 NUM_TRAIN_EPOCHS=2 bash task_natural_reasoning.sh
```
