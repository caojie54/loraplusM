"""Parallel trainer for LoRA plus randomly selected full-rank modules."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .fp32_shadow_optimizer import Fp32ShadowAdamW
from .module_selection import CompensationModuleManager


Batch = Dict[str, torch.Tensor]
UpdateBatch = List[Batch]
NamedParameter = Tuple[str, torch.nn.Parameter]


class ParallelLoraPlusMTrainer:
    """Run one backward pass per batch and step LoRA/module optimizers separately."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_dataset,
        data_collator,
        module_manager: CompensationModuleManager,
        output_dir: str,
        batch_size: int,
        gradient_accumulation_steps: int,
        num_train_epochs: float,
        learning_rate: float,
        module_learning_rate: float,
        weight_decay: float,
        warmup_steps: int,
        lr_scheduler_type: str,
        selection_interval: int,
        logging_steps: int,
        seed: int,
        bf16: bool,
        max_grad_norm: float = 1.0,
        dataloader_num_workers: int = 0,
        lora_optimizer_dtype: str = "bf16",
        module_optimizer_dtype: str = "bf16",
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.data_collator = data_collator
        self.module_manager = module_manager
        self.output_dir = output_dir
        self.batch_size = int(batch_size)
        self.gradient_accumulation_steps = max(1, int(gradient_accumulation_steps))
        self.num_train_epochs = float(num_train_epochs)
        self.learning_rate = float(learning_rate)
        self.module_learning_rate = float(module_learning_rate)
        self.weight_decay = float(weight_decay)
        self.warmup_steps = int(warmup_steps)
        self.lr_scheduler_type = lr_scheduler_type
        if self.lr_scheduler_type not in {"constant", "constant_with_warmup", "linear"}:
            raise ValueError(f"Unsupported lr_scheduler_type: {self.lr_scheduler_type}")
        self.selection_interval = max(1, int(selection_interval))
        self.logging_steps = max(1, int(logging_steps))
        self.seed = int(seed)
        self.bf16 = bool(bf16)
        self.max_grad_norm = float(max_grad_norm)
        self.dataloader_num_workers = int(dataloader_num_workers)
        self.lora_optimizer_dtype = lora_optimizer_dtype
        self.module_optimizer_dtype = module_optimizer_dtype
        if self.lora_optimizer_dtype not in {"bf16", "fp32"}:
            raise ValueError(f"Unsupported lora_optimizer_dtype: {self.lora_optimizer_dtype}")
        if self.module_optimizer_dtype not in {"bf16", "fp32"}:
            raise ValueError(f"Unsupported module_optimizer_dtype: {self.module_optimizer_dtype}")

        self.global_step = 0
        self.total_updates = 0
        self._module_optimizer: Optional[torch.optim.Optimizer] = None
        self._module_optimizer_rebuilds = 0
        self._static_selected_names: Optional[List[str]] = None
        self._train_log_path = os.path.join(output_dir, "train_log.jsonl")
        self._trainable_params_path = os.path.join(output_dir, "trainable_params.json")
        self._module_param_records: List[Dict[str, object]] = []
        self._losses: List[float] = []

    def train(self) -> Dict[str, object]:
        os.makedirs(self.output_dir, exist_ok=True)
        for path in (self._train_log_path, self._trainable_params_path):
            if os.path.exists(path):
                os.remove(path)
        self._module_param_records = []
        self._losses = []
        self.global_step = 0
        self.total_updates = self._planned_updates()

        self.model.train()
        self._select_modules_for_new_block(step=0, initial=True)
        self.module_manager.set_trainable_for_current_selection()
        self._record_trainable_params(block_index=0, reason="initial")

        lora_optimizer = self._create_optimizer(
            self.module_manager.lora_named_parameters(),
            self.learning_rate,
            include_frozen=True,
            optimizer_dtype=self.lora_optimizer_dtype,
        )
        self._module_optimizer = self._create_module_optimizer()

        start = time.time()
        progress = tqdm(total=self.total_updates, desc="parallel-train", dynamic_ncols=True)
        epoch_index = 0
        try:
            while self.global_step < self.total_updates:
                dataloader = self._build_dataloader(epoch_index)
                for update_batch in self._iter_update_batches(dataloader):
                    if self.global_step >= self.total_updates:
                        break
                    self._maybe_rebuild_for_block_boundary()
                    loss_value = self._run_parallel_update(update_batch, lora_optimizer, self._module_optimizer)
                    self._losses.append(loss_value)
                    self.global_step += 1
                    progress.update(1)
                    self._maybe_log(loss_value)
                epoch_index += 1
        finally:
            progress.close()

        runtime = time.time() - start
        self.module_manager.freeze_all_modules()
        metrics = self._save_trainable_param_stats(runtime=runtime)
        with open(os.path.join(self.output_dir, "train_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"[loraplusM] train metrics: {metrics}", flush=True)
        self._discard_module_optimizer()
        if isinstance(lora_optimizer, Fp32ShadowAdamW):
            lora_optimizer.zero_grad(set_to_none=True)
        return metrics

    def _planned_updates(self) -> int:
        micro_batches_per_epoch = math.ceil(len(self.train_dataset) / self.batch_size)
        updates_per_epoch = math.ceil(micro_batches_per_epoch / self.gradient_accumulation_steps)
        return max(1, math.ceil(updates_per_epoch * self.num_train_epochs))

    def _build_dataloader(self, epoch_index: int) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(self.seed + epoch_index)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
            num_workers=self.dataloader_num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator,
        )

    def _iter_update_batches(self, dataloader: DataLoader) -> Iterable[UpdateBatch]:
        update_batch: UpdateBatch = []
        for micro_batch in dataloader:
            update_batch.append(micro_batch)
            if len(update_batch) == self.gradient_accumulation_steps:
                yield update_batch
                update_batch = []
        if update_batch:
            yield update_batch

    def _maybe_rebuild_for_block_boundary(self) -> None:
        if self.global_step == 0 or self.module_manager.method == "lora":
            return
        if self.global_step % self.selection_interval != 0:
            return
        self._select_modules_for_new_block(step=self.global_step, initial=False)
        self.module_manager.set_trainable_for_current_selection()
        self._discard_module_optimizer()
        self._module_optimizer = self._create_module_optimizer()
        self._record_trainable_params(block_index=len(self._module_param_records), reason="block_boundary")

    def _select_modules_for_new_block(self, step: int, initial: bool) -> None:
        method = self.module_manager.method
        if method == "lora":
            return
        if method == "static_random":
            if self._static_selected_names is None:
                self._static_selected_names = self.module_manager.select_random(step=step, reason="static_random")
            else:
                self.module_manager.record_selection(self._static_selected_names, step=step, reason="static_random_reuse")
            return
        if method == "dynamic_random":
            self.module_manager.select_random(step=step, reason="dynamic_random")
            return
        raise ValueError(f"Unsupported method: {method}")

    def _run_parallel_update(
        self,
        update_batch: UpdateBatch,
        lora_optimizer: torch.optim.Optimizer,
        module_optimizer: Optional[torch.optim.Optimizer],
    ) -> float:
        self.module_manager.set_trainable_for_current_selection()
        self._set_optimizer_lr(lora_optimizer, self.learning_rate)
        if module_optimizer is not None:
            self._set_optimizer_lr(module_optimizer, self.module_learning_rate)
        lora_optimizer.zero_grad(set_to_none=True)
        if module_optimizer is not None:
            module_optimizer.zero_grad(set_to_none=True)
        self.module_manager.clear_all_grads()

        loss_value = self._backward_update_batch(update_batch)

        lora_named_params = self.module_manager.lora_named_parameters()
        if isinstance(lora_optimizer, Fp32ShadowAdamW):
            lora_optimizer.sync_lp_grads_to_hp(clear_lp_grads=True)
            self._clip_gradients(lora_optimizer.hp_parameters_for_lp(lora_named_params))
            lora_optimizer.step(sync_grads=False)
        else:
            self._clip_gradients([param for _, param in lora_named_params])
            lora_optimizer.step()

        if module_optimizer is not None:
            module_named_params = self.module_manager.selected_module_named_parameters()
            if isinstance(module_optimizer, Fp32ShadowAdamW):
                module_optimizer.sync_lp_grads_to_hp(clear_lp_grads=True)
                self._clip_gradients(module_optimizer.hp_parameters_for_lp(module_named_params))
                module_optimizer.step(sync_grads=False)
            else:
                self._clip_gradients([param for _, param in module_named_params])
                module_optimizer.step()
            module_optimizer.zero_grad(set_to_none=True)
        lora_optimizer.zero_grad(set_to_none=True)
        return loss_value

    def _backward_update_batch(self, update_batch: UpdateBatch) -> float:
        total_loss = 0.0
        scale = 1.0 / max(1, len(update_batch))
        for micro_batch in update_batch:
            inputs = self._move_to_device(micro_batch)
            with self._autocast_context():
                outputs = self.model(**inputs)
                loss = outputs.loss
            total_loss += float(loss.detach().float().item())
            (loss * scale).backward()
        return total_loss / max(1, len(update_batch))

    def _autocast_context(self):
        if not torch.cuda.is_available():
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16)

    def _move_to_device(self, batch: Batch) -> Batch:
        device = self._model_input_device()
        return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}

    def _model_input_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _create_module_optimizer(self) -> Optional[torch.optim.Optimizer]:
        if self.module_manager.method == "lora":
            return None
        named_params = self.module_manager.selected_module_named_parameters()
        if not named_params:
            return None
        optimizer = self._create_optimizer(
            named_params,
            self.module_learning_rate,
            include_frozen=False,
            optimizer_dtype=self.module_optimizer_dtype,
        )
        self._module_optimizer_rebuilds += 1
        print(
            f"[loraplusM] module optimizer rebuild={self._module_optimizer_rebuilds} "
            f"selected={len(self.module_manager.selected_names)} dtype={self.module_optimizer_dtype}",
            flush=True,
        )
        return optimizer

    def _create_optimizer(
        self,
        named_params: List[NamedParameter],
        learning_rate: float,
        include_frozen: bool,
        optimizer_dtype: str,
    ) -> torch.optim.Optimizer:
        if optimizer_dtype == "fp32":
            return Fp32ShadowAdamW(
                named_params=named_params,
                lr=learning_rate,
                weight_decay=self.weight_decay,
                use_weight_decay=self._use_weight_decay,
                include_frozen=include_frozen,
            )

        decay_params: List[torch.nn.Parameter] = []
        no_decay_params: List[torch.nn.Parameter] = []
        for name, param in named_params:
            if not include_frozen and not param.requires_grad:
                continue
            if self._use_weight_decay(name, param):
                decay_params.append(param)
            else:
                no_decay_params.append(param)
        if not decay_params and not no_decay_params:
            raise RuntimeError("No parameters were provided to AdamW.")
        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": self.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=learning_rate,
        )

    def _discard_module_optimizer(self) -> None:
        if self._module_optimizer is None:
            return
        if isinstance(self._module_optimizer, Fp32ShadowAdamW):
            self._module_optimizer.close()
        else:
            self._module_optimizer.zero_grad(set_to_none=True)
            self._module_optimizer.state.clear()
            for group in self._module_optimizer.param_groups:
                group["params"] = []
        self._module_optimizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _use_weight_decay(self, name: str, param: Optional[torch.nn.Parameter] = None) -> bool:
        no_decay_terms = ("bias", "layer_norm.weight", "LayerNorm.weight", "norm.weight")
        if any(term in name for term in no_decay_terms):
            return False
        return param is None or len(param.shape) >= 2

    def _set_optimizer_lr(self, optimizer: torch.optim.Optimizer, base_lr: float) -> None:
        lr = self._lr_for_step(self.global_step, base_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

    def _lr_for_step(self, completed_steps: int, base_lr: float) -> float:
        if self.lr_scheduler_type == "constant":
            return base_lr
        if self.lr_scheduler_type == "constant_with_warmup":
            if self.warmup_steps <= 0:
                return base_lr
            return base_lr * min(1.0, completed_steps / self.warmup_steps)
        if self.lr_scheduler_type == "linear":
            if self.warmup_steps > 0 and completed_steps < self.warmup_steps:
                return base_lr * completed_steps / self.warmup_steps
            remaining = max(0, self.total_updates - completed_steps)
            decay_steps = max(1, self.total_updates - self.warmup_steps)
            return base_lr * remaining / decay_steps
        raise ValueError(f"Unsupported lr_scheduler_type: {self.lr_scheduler_type}")

    def _clip_gradients(self, params: List[torch.nn.Parameter]) -> None:
        if self.max_grad_norm and self.max_grad_norm > 0:
            params_with_grad = [param for param in params if param.grad is not None]
            if params_with_grad:
                torch.nn.utils.clip_grad_norm_(params_with_grad, self.max_grad_norm)

    def _record_trainable_params(self, block_index: int, reason: str) -> None:
        lora_trainable = self._count_unique_params(
            [(name, param) for name, param in self.module_manager.lora_named_parameters() if param.requires_grad]
        )
        selected_module_params = self._count_unique_params(self.module_manager.selected_module_named_parameters())
        current_trainable = self._count_current_trainable_params()
        record = {
            "block_index": int(block_index),
            "step": int(self.global_step),
            "reason": reason,
            "method": self.module_manager.method,
            "selected_module_count": int(len(self.module_manager.selected_names)),
            "selected_names": list(self.module_manager.selected_names),
            "module_trainable_params": int(selected_module_params),
            "lora_trainable_params": int(lora_trainable),
            "current_trainable_params": int(current_trainable),
            "module_selected_param_ratio": float(selected_module_params / max(1, self.module_manager.total_model_params)),
            "ratio_denominator": "total_model_params",
            "lora_optimizer_update_dtype": self.lora_optimizer_dtype,
            "module_optimizer_update_dtype": self.module_optimizer_dtype,
        }
        self._module_param_records.append(record)
        print(
            f"[loraplusM] trainable block={block_index} step={self.global_step} "
            f"lora={lora_trainable} module={selected_module_params} current={current_trainable}",
            flush=True,
        )

    def _save_trainable_param_stats(self, runtime: float) -> Dict[str, object]:
        lora_total = self._count_unique_params(self.module_manager.lora_named_parameters())
        records = list(self._module_param_records)
        module_values = [int(record["module_trainable_params"]) for record in records if int(record["module_trainable_params"]) > 0]
        lora_values = [int(record["lora_trainable_params"]) for record in records]
        module_average = float(sum(module_values) / len(module_values)) if module_values else None
        lora_average = float(sum(lora_values) / len(lora_values)) if lora_values else float(lora_total)
        metrics: Dict[str, object] = {
            "train_runtime": float(runtime),
            "train_updates": int(self.global_step),
            "train_loss": float(sum(self._losses) / max(1, len(self._losses))),
            "method": self.module_manager.method,
            "selection_interval": int(self.selection_interval),
            "lora_total_params": int(lora_total),
            "lora_average_trainable_params": float(lora_average),
            "module_average_trainable_params": module_average,
            "module_optimizer_rebuilds": int(self._module_optimizer_rebuilds),
            "module_optimizer_reset_each_block": self.module_manager.method != "lora",
            "module_trainable_params_by_block": records,
            "total_model_params": int(self.module_manager.total_model_params),
            "total_candidate_module_params": int(self.module_manager.total_candidate_params),
            "ratio_denominator": "total_model_params",
            "lora_optimizer_update_dtype": self.lora_optimizer_dtype,
            "module_optimizer_update_dtype": self.module_optimizer_dtype,
            "max_cuda_memory_gib": self._max_cuda_memory_gib(),
        }
        with open(self._trainable_params_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        return metrics

    def _maybe_log(self, loss_value: float) -> None:
        if self.global_step % self.logging_steps != 0:
            return
        record = {
            "step": int(self.global_step),
            "loss": float(loss_value),
            "avg_loss": float(sum(self._losses[-self.logging_steps :]) / max(1, len(self._losses[-self.logging_steps :]))),
            "lora_lr": self._lr_for_step(self.global_step, self.learning_rate),
            "module_lr": self._lr_for_step(self.global_step, self.module_learning_rate),
            "selected_module_count": int(len(self.module_manager.selected_names)),
            "current_trainable_params": int(self._count_current_trainable_params()),
            "max_cuda_memory_gib": self._max_cuda_memory_gib(),
        }
        with open(self._train_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[loraplusM] log {record}", flush=True)

    def _count_unique_params(self, named_params: Iterable[NamedParameter]) -> int:
        seen = set()
        total = 0
        for _, param in named_params:
            param_id = id(param)
            if param_id in seen:
                continue
            seen.add(param_id)
            total += param.numel()
        return int(total)

    def _count_current_trainable_params(self) -> int:
        return int(sum(param.numel() for param in self.model.parameters() if param.requires_grad))

    def _max_cuda_memory_gib(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return float(torch.cuda.max_memory_allocated() / 1024**3)
