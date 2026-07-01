"""Candidate discovery and random module selection for parallel LoRA+module training."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch import nn


NamedParameter = Tuple[str, nn.Parameter]


@dataclass
class CandidateModule:
    """A PEFT LoRA linear module whose frozen base weight can be trained."""

    name: str
    short_name: str
    num_params: int
    weight_shape: List[int]
    module: nn.Module

    def to_json(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "short_name": self.short_name,
            "num_params": self.num_params,
            "weight_shape": self.weight_shape,
        }


def _target_match(module_name: str, target_modules: Sequence[str]) -> bool:
    return module_name.split(".")[-1] in set(target_modules)


def _is_peft_lora_linear(module: nn.Module) -> bool:
    base_layer = getattr(module, "base_layer", None)
    return (
        base_layer is not None
        and isinstance(base_layer, nn.Linear)
        and hasattr(module, "lora_A")
        and hasattr(module, "lora_B")
    )


def collect_candidate_modules(model: nn.Module, target_modules: Sequence[str]) -> List[CandidateModule]:
    candidates: List[CandidateModule] = []
    for module_name, module in model.named_modules():
        if not _target_match(module_name, target_modules) or not _is_peft_lora_linear(module):
            continue
        weight = module.base_layer.weight
        num_params = weight.numel()
        if getattr(module.base_layer, "bias", None) is not None:
            num_params += module.base_layer.bias.numel()
        candidates.append(
            CandidateModule(
                name=module_name,
                short_name=module_name.split(".")[-1],
                num_params=int(num_params),
                weight_shape=list(weight.shape),
                module=module,
            )
        )
    return candidates


class CompensationModuleManager:
    """Owns module candidates and trainability for parallel LoRA+module training."""

    def __init__(
        self,
        model: nn.Module,
        target_modules: Sequence[str],
        method: str,
        param_ratio: float = 0.02,
        total_model_params: Optional[int] = None,
        seed: int = 0,
        history_path: Optional[str] = None,
    ) -> None:
        if method not in {"lora", "static_random", "dynamic_random"}:
            raise ValueError(f"Unsupported method: {method}")
        self.model = model
        self.target_modules = list(target_modules)
        self.method = method
        self.param_ratio = float(param_ratio)
        self.rng = random.Random(seed)
        self.history_path = history_path
        self.candidates = collect_candidate_modules(model, target_modules)
        self.candidate_by_name = {candidate.name: candidate for candidate in self.candidates}
        self.managed_param_ids: Set[int] = set()
        self.selected_names: List[str] = []
        self.selection_step = -1
        self.selection_records: List[Dict[str, object]] = []
        self.total_candidate_params = int(sum(candidate.num_params for candidate in self.candidates))
        self.total_model_params = int(total_model_params) if total_model_params is not None else self._count_original_model_params()
        if self.enabled and (not math.isfinite(self.param_ratio) or self.param_ratio <= 0):
            raise ValueError("compensation_ratio must be a positive finite value when module training is enabled.")
        self._register_managed_params()
        self.record_selection([], step=-1, reason="init")

    @property
    def enabled(self) -> bool:
        return self.method != "lora"

    def _register_managed_params(self) -> None:
        for candidate in self.candidates:
            base_layer = candidate.module.base_layer
            self.managed_param_ids.add(id(base_layer.weight))
            if getattr(base_layer, "bias", None) is not None:
                self.managed_param_ids.add(id(base_layer.bias))

    def _count_original_model_params(self) -> int:
        total = int(sum(param.numel() for name, param in self.model.named_parameters() if "lora_" not in name))
        if total > 0:
            return total
        return int(sum(param.numel() for param in self.model.parameters()))

    def save_candidates(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "target_modules": self.target_modules,
                    "method": self.method,
                    "param_ratio": self.param_ratio,
                    "ratio_denominator": "total_model_params",
                    "total_model_params": self.total_model_params,
                    "total_candidate_params": self.total_candidate_params,
                    "candidates": [candidate.to_json() for candidate in self.candidates],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def lora_named_parameters(self) -> List[NamedParameter]:
        return [(name, param) for name, param in self.model.named_parameters() if "lora_" in name]

    def selected_module_named_parameters(self) -> List[NamedParameter]:
        selected = set(self.selected_names)
        params: List[NamedParameter] = []
        for candidate in self.candidates:
            if candidate.name not in selected:
                continue
            base_layer = candidate.module.base_layer
            params.append((f"{candidate.name}.base_layer.weight", base_layer.weight))
            if getattr(base_layer, "bias", None) is not None:
                params.append((f"{candidate.name}.base_layer.bias", base_layer.bias))
        return params

    def selected_lora_named_parameters(self) -> List[NamedParameter]:
        selected = set(self.selected_names)
        params: List[NamedParameter] = []
        for candidate in self.candidates:
            if candidate.name not in selected:
                continue
            params.extend(self._candidate_lora_named_parameters(candidate))
        return params

    def _candidate_lora_named_parameters(self, candidate: CandidateModule) -> List[NamedParameter]:
        params: List[NamedParameter] = []
        lora_a = getattr(candidate.module, "lora_A", None)
        lora_b = getattr(candidate.module, "lora_B", None)
        if lora_a is not None:
            for adapter_name, layer in lora_a.items():
                params.append((f"{candidate.name}.lora_A.{adapter_name}.weight", layer.weight))
        if lora_b is not None:
            for adapter_name, layer in lora_b.items():
                params.append((f"{candidate.name}.lora_B.{adapter_name}.weight", layer.weight))
        return params

    def set_trainable_for_current_selection(self) -> None:
        """Train selected base modules and all non-selected LoRA weights in parallel."""
        selected_lora_ids = {id(param) for _, param in self.selected_lora_named_parameters()}
        for name, param in self.model.named_parameters():
            if "lora_" in name:
                trainable = self.method == "lora" or id(param) not in selected_lora_ids
                param.requires_grad_(trainable)
                if not trainable:
                    param.grad = None
            else:
                param.requires_grad_(False)
                param.grad = None

        if self.method == "lora":
            return

        selected = set(self.selected_names)
        for candidate in self.candidates:
            trainable = candidate.name in selected
            base_layer = candidate.module.base_layer
            base_layer.weight.requires_grad_(trainable)
            if not trainable:
                base_layer.weight.grad = None
            if getattr(base_layer, "bias", None) is not None:
                base_layer.bias.requires_grad_(trainable)
                if not trainable:
                    base_layer.bias.grad = None

    def freeze_all_modules(self) -> None:
        for candidate in self.candidates:
            base_layer = candidate.module.base_layer
            base_layer.weight.requires_grad_(False)
            base_layer.weight.grad = None
            if getattr(base_layer, "bias", None) is not None:
                base_layer.bias.requires_grad_(False)
                base_layer.bias.grad = None

    def clear_all_grads(self) -> None:
        for param in self.model.parameters():
            param.grad = None

    def select_random(self, step: int, reason: str) -> List[str]:
        selected = self._choose_random_by_budget()
        return self.record_selection([candidate.name for candidate in selected], step=step, reason=reason)

    def record_selection(self, selected_names: Iterable[str], step: int, reason: str) -> List[str]:
        self.selected_names = [name for name in selected_names if name in self.candidate_by_name]
        self.selection_step = int(step)
        self._record_selection(step=step, reason=reason)
        return self.selected_names

    def _choose_random_by_budget(self) -> List[CandidateModule]:
        if not self.candidates:
            return []
        shuffled = list(self.candidates)
        self.rng.shuffle(shuffled)
        return self._choose_by_budget(shuffled)

    def _choose_by_budget(self, candidates: Sequence[CandidateModule]) -> List[CandidateModule]:
        budget = max(1, int(self.total_model_params * self.param_ratio))
        selected: List[CandidateModule] = []
        used = 0
        for candidate in candidates:
            if selected and used + candidate.num_params > budget:
                continue
            selected.append(candidate)
            used += candidate.num_params
            if used >= budget:
                break
        return selected or [candidates[0]]

    def _record_selection(self, step: int, reason: str) -> None:
        selected_params = sum(self.candidate_by_name[name].num_params for name in self.selected_names)
        selected_lora_params = sum(param.numel() for _, param in self.selected_lora_named_parameters())
        record: Dict[str, object] = {
            "step": int(step),
            "reason": reason,
            "selected_names": list(self.selected_names),
            "selected_short_names": [self.candidate_by_name[name].short_name for name in self.selected_names],
            "selected_params": int(selected_params),
            "selected_param_ratio": float(selected_params / max(1, self.total_model_params)),
            "selected_candidate_param_ratio": float(selected_params / max(1, self.total_candidate_params)),
            "selected_lora_params_frozen": int(selected_lora_params),
            "ratio_denominator": "total_model_params",
        }
        self.selection_records.append(record)
        self._append_history(record)
        print(
            f"[loraplusM] step={step} reason={reason} selected={len(self.selected_names)} "
            f"module_params={selected_params} ratio={record['selected_param_ratio']:.6f} "
            f"frozen_lora_params={selected_lora_params}",
            flush=True,
        )
        for name in self.selected_names[:20]:
            print(f"[loraplusM]   {name}", flush=True)

    def _append_history(self, record: Dict[str, object]) -> None:
        if not self.history_path:
            return
        os.makedirs(os.path.dirname(self.history_path), exist_ok=True)
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def set_lora_only_trainable(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_("lora_" in name)
        if "lora_" not in name:
            param.grad = None
