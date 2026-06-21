import math

import numpy as np
import torch
import torch.nn.functional as F

from .interfaces import EarlyEvalInput, EarlyEvalOutput, StaticMetrics


def evaluate_static(logits: torch.Tensor, labels: torch.Tensor) -> StaticMetrics:
    pred = torch.argmax(logits, dim=1)
    tp = int(((pred == 1) & (labels == 1)).sum().item())
    tn = int(((pred == 0) & (labels == 0)).sum().item())
    fp = int(((pred == 1) & (labels == 0)).sum().item())
    fn = int(((pred == 0) & (labels == 1)).sum().item())

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    return StaticMetrics(accuracy=acc, precision=precision, recall=recall, f1=f1)


def evaluate_early(early_input: EarlyEvalInput, policy=None) -> EarlyEvalOutput:
    mode = "argmax_depressed"
    threshold = 0.5
    min_steps = 1
    consecutive = 1
    if isinstance(policy, dict):
        mode = policy.get("mode", mode)
        threshold = float(policy.get("threshold", threshold))
        min_steps = max(int(policy.get("min_steps", min_steps)), 1)
        consecutive = max(int(policy.get("consecutive", consecutive)), 1)

    labels = early_input.labels.tolist()
    trigger_index: list[int | None] = []
    pred_labels: list[int] = []

    for user_logits in early_input.user_video_logits:
        trigger = None
        streak = 0
        for idx, logits in enumerate(user_logits):
            if mode == "prob_threshold":
                prob = float(F.softmax(logits, dim=0)[1].item())
                detected = prob >= threshold
            else:
                detected = int(torch.argmax(logits).item()) == 1
            if idx + 1 < min_steps:
                detected = False
            if detected:
                streak += 1
            else:
                streak = 0
            if streak >= consecutive:
                trigger = idx
                break
        trigger_index.append(trigger)
        pred_labels.append(1 if trigger is not None else 0)

    pred = torch.tensor(pred_labels, dtype=torch.long)
    gold = early_input.labels.to(dtype=torch.long)
    tp = int(((pred == 1) & (gold == 1)).sum().item())
    fp = int(((pred == 1) & (gold == 0)).sum().item())
    fn = int(((pred == 0) & (gold == 1)).sum().item())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1_erd = (2 * precision * recall) / max(precision + recall, 1e-12)

    c_fp = 0.4545
    c_fn = 1.0
    c_tp = 1.0

    def _lco(k: int, o: int) -> float:
        return 1.0 - 1.0 / (1.0 + torch.exp(torch.tensor(float(k - o))).item())

    def _erde(o: int) -> float:
        costs = []
        for y, yhat, trig in zip(labels, pred_labels, trigger_index):
            if yhat == 1 and y == 0:
                costs.append(c_fp)
            elif yhat == 0 and y == 1:
                costs.append(c_fn)
            elif yhat == 1 and y == 1:
                k = trig if trig is not None else 10**6
                costs.append(_lco(k, o) * c_tp)
            else:
                costs.append(0.0)
        return float(sum(costs) / max(len(costs), 1))

    def _f1_latency() -> float:
        P = 0.037
        delays = []
        for y, yhat, trig, logits_seq in zip(
            labels, pred_labels, trigger_index, early_input.user_video_logits
        ):
            if y == 1:
                delays.append(trig if trig is not None else len(logits_seq))
            else:
                delays.append(0)

        tp_delays = [delays[i] for i in range(len(labels)) if pred_labels[i] == 1 and labels[i] == 1]
        if not tp_delays:
            return 0.0

        penalties = [-1.0 + 2.0 / (1.0 + math.exp(-P * d)) for d in tp_delays]
        spd = 1.0 - float(np.median(penalties))
        return f1_erd * spd

    erde5 = _erde(5)
    erde10 = _erde(10)

    return EarlyEvalOutput(
        trigger_index=trigger_index,
        pred_labels=pred_labels,
        metadata={
            "implemented": True,
            "policy": mode,
            "threshold": threshold if mode == "prob_threshold" else None,
            "min_steps": min_steps,
            "consecutive": consecutive,
            "f1_erd": f1_erd,
            "f1_latency": _f1_latency(),
            "erde5": erde5,
            "erde10": erde10,
        },
    )
