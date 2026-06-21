from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class StaticMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float


@dataclass
class EarlyEvalInput:
    user_ids: list[str]
    user_video_logits: list[torch.Tensor]
    labels: torch.Tensor


@dataclass
class EarlyEvalOutput:
    trigger_index: list[int | None]
    pred_labels: list[int]
    metadata: dict[str, Any]
