"""Trainer extension for LoRA plus dynamic compensation modules."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from transformers import Trainer

from .module_selection import CompensationModuleManager


class LoraPlusMTrainer(Trainer):
    """Trainer that keeps LoRA trainable and dynamically unfreezes selected base modules."""

    def __init__(
        self,
        *args,
        module_manager: Optional[CompensationModuleManager] = None,
        selection_interval: int = 50,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.module_manager = module_manager
        self.selection_interval = max(1, selection_interval)
        self._last_selection_global_step: Optional[int] = None

    def create_optimizer(self):
        """Include candidate base weights in optimizer groups even while currently frozen."""
        if self.optimizer is not None:
            return self.optimizer

        decay_parameters = set(self.get_decay_parameter_names(self.model))
        optimizer_grouped_parameters = [
            {
                "params": [],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [],
                "weight_decay": 0.0,
            },
        ]

        for name, param in self.model.named_parameters():
            managed = (
                self.module_manager is not None
                and self.module_manager.enabled
                and self.module_manager.is_managed_param(param)
            )
            if not param.requires_grad and not managed:
                continue
            group_idx = 0 if name in decay_parameters else 1
            optimizer_grouped_parameters[group_idx]["params"].append(param)

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, self.model)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, torch.Tensor],
        num_items_in_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._maybe_update_compensation_modules(model, inputs)
        return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

    def _maybe_update_compensation_modules(self, model: torch.nn.Module, inputs: Dict[str, torch.Tensor]) -> None:
        manager = self.module_manager
        if manager is None or not manager.enabled:
            return

        global_step = int(self.state.global_step)
        if self._last_selection_global_step == global_step:
            return

        if manager.method == "static_random":
            if manager.selection_step < 0:
                manager.select_random(step=global_step, reason="static_random")
                self._last_selection_global_step = global_step
            return

        if global_step % self.selection_interval != 0:
            return

        if manager.method == "dynamic_random":
            manager.select_random(step=global_step, reason="dynamic_random")
        elif manager.method == "alpha":
            self._run_alpha_probe(model, inputs, global_step)
        else:
            raise ValueError(f"Unsupported method: {manager.method}")

        self._last_selection_global_step = global_step

    def _run_alpha_probe(self, model: torch.nn.Module, inputs: Dict[str, torch.Tensor], global_step: int) -> None:
        """Run an extra LoRA-only backward pass on the current micro-batch and score modules."""
        assert self.module_manager is not None
        was_training = model.training
        model.train()

        # The probe must observe LoRA-only gradients, so no full-rank compensation module is active.
        self.module_manager.apply_selection([], step=global_step, reason="alpha_probe_lora_only")
        model.zero_grad(set_to_none=True)

        prepared_inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, prepared_inputs)
        if self.args.n_gpu > 1:
            loss = loss.mean()

        self.accelerator.backward(loss)
        scores = self.module_manager.score_from_lora_grads()
        model.zero_grad(set_to_none=True)
        self.module_manager.clear_managed_grads()
        self.module_manager.select_by_alpha_scores(scores=scores, step=global_step)

        if not was_training:
            model.eval()
