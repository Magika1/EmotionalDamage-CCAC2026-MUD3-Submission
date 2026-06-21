import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.evaluation.evaluator import evaluate_static


def _unpack_batch(batch):
    if len(batch) == 3:
        return batch
    x, y = batch
    return x, None, y


def build_prefix_mask(mask: torch.Tensor, ratio: float) -> torch.Tensor:
    lengths = mask.sum(dim=1).to(dtype=torch.long)
    prefix_lengths = torch.ceil(lengths.float() * float(ratio)).to(dtype=torch.long)
    prefix_lengths = torch.clamp(prefix_lengths, min=1)
    prefix_lengths = torch.minimum(prefix_lengths, lengths)
    positions = torch.arange(mask.size(1), device=mask.device).unsqueeze(0)
    return positions < prefix_lengths.unsqueeze(1)


def extract_final_logits(model_output):
    if isinstance(model_output, dict):
        return model_output["final_logits"]
    return model_output


def extract_moe_aux_loss(model_output):
    if not isinstance(model_output, dict) or "moe_aux_loss" not in model_output:
        return None
    aux_loss = model_output["moe_aux_loss"]
    aux_weight = model_output.get("moe_aux_loss_weight", 1.0)
    return aux_loss * aux_weight


def build_step_loss_indices(mask: torch.Tensor, positions: list[float]) -> torch.Tensor:
    lengths = mask.sum(dim=1).to(dtype=torch.long)
    if torch.any(lengths <= 0):
        raise ValueError("step_loss requires at least one valid video per user")
    cols = []
    for pos in positions:
        idx = torch.ceil(lengths.float() * float(pos)).to(dtype=torch.long) - 1
        idx = torch.clamp(idx, min=0)
        idx = torch.minimum(idx, lengths - 1)
        cols.append(idx)
    if not cols:
        return torch.empty((mask.size(0), 0), dtype=torch.long, device=mask.device)
    return torch.stack(cols, dim=1)


def _normalize_early_loss_config(early_loss: dict | None) -> dict:
    if not isinstance(early_loss, dict) or not early_loss.get("enabled", False):
        return {"enabled": False, "alpha": 0.0, "prefix_ratios": []}
    return {
        "enabled": True,
        "alpha": float(early_loss.get("alpha", 0.5)),
        "prefix_ratios": [float(r) for r in early_loss.get("prefix_ratios", [])],
    }


def _normalize_step_loss_config(step_loss: dict | None) -> dict:
    if not isinstance(step_loss, dict) or not step_loss.get("enabled", False):
        return {"enabled": False, "alpha": 0.0, "positions": []}
    return {
        "enabled": True,
        "alpha": float(step_loss.get("alpha", 0.75)),
        "positions": [float(r) for r in step_loss.get("positions", [])],
    }


def _normalize_consistency_loss_config(consistency_loss: dict | None) -> dict:
    if not isinstance(consistency_loss, dict) or not consistency_loss.get("enabled", False):
        return {"enabled": False, "alpha": 0.0, "prefix_ratios": [], "temperature": 1.0}
    return {
        "enabled": True,
        "alpha": float(consistency_loss.get("alpha", 0.1)),
        "prefix_ratios": [float(r) for r in consistency_loss.get("prefix_ratios", [])],
        "temperature": max(float(consistency_loss.get("temperature", 1.0)), 1e-6),
    }


def _normalize_negative_early_penalty_config(
    negative_early_penalty: dict | None,
) -> dict:
    if (
        not isinstance(negative_early_penalty, dict)
        or not negative_early_penalty.get("enabled", False)
    ):
        return {"enabled": False, "alpha": 0.0, "prefix_ratios": [], "margin": 0.5}
    return {
        "enabled": True,
        "alpha": float(negative_early_penalty.get("alpha", 0.25)),
        "prefix_ratios": [
            float(r) for r in negative_early_penalty.get("prefix_ratios", [])
        ],
        "margin": float(negative_early_penalty.get("margin", 0.5)),
    }


def _normalize_early_ranking_loss_config(early_ranking_loss: dict | None) -> dict:
    if (
        not isinstance(early_ranking_loss, dict)
        or not early_ranking_loss.get("enabled", False)
    ):
        return {
            "enabled": False,
            "weight": 0.0,
            "prefix_ratios": [],
            "mode": "pairwise_hinge",
            "margin": 0.1,
            "score": "prob",
        }
    return {
        "enabled": True,
        "weight": float(early_ranking_loss.get("weight", 0.1)),
        "prefix_ratios": [
            float(r) for r in early_ranking_loss.get("prefix_ratios", [])
        ],
        "mode": str(early_ranking_loss.get("mode", "pairwise_hinge")),
        "margin": float(early_ranking_loss.get("margin", 0.1)),
        "score": str(early_ranking_loss.get("score", "prob")),
    }


def negative_early_penalty_loss(
    prefix_logits: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    neg_mask = labels == 0
    if not bool(torch.any(neg_mask)):
        return prefix_logits.sum() * 0.0
    dep_prob = F.softmax(prefix_logits, dim=-1)[:, 1]
    return torch.relu(dep_prob[neg_mask] - float(margin)).mean()


def compute_early_ranking_loss(
    prefix_logits: torch.Tensor,
    labels: torch.Tensor,
    mode: str = "pairwise_hinge",
    margin: float = 0.1,
    score: str = "prob",
) -> torch.Tensor:
    if score != "prob":
        raise ValueError(f"Unknown early_ranking_loss score: {score}")
    pos_mask = labels == 1
    neg_mask = labels == 0
    if not bool(torch.any(pos_mask)) or not bool(torch.any(neg_mask)):
        return prefix_logits.sum() * 0.0

    dep_score = F.softmax(prefix_logits, dim=-1)[:, 1]
    pos_scores = dep_score[pos_mask]
    neg_scores = dep_score[neg_mask]

    if mode == "pairwise_hinge":
        diffs = pos_scores[:, None] - neg_scores[None, :]
        return torch.relu(float(margin) - diffs).mean()
    if mode == "pairwise_logistic":
        diffs = pos_scores[:, None] - neg_scores[None, :]
        return F.softplus(-diffs).mean()
    if mode == "hardest_hinge":
        hardest_neg = neg_scores.max()
        return torch.relu(float(margin) - (pos_scores - hardest_neg)).mean()
    raise ValueError(f"Unknown early_ranking_loss mode: {mode}")


def early_ranking_loss(
    prefix_logits: torch.Tensor,
    labels: torch.Tensor,
    mode: str = "pairwise_hinge",
    margin: float = 0.1,
    score: str = "prob",
) -> torch.Tensor:
    return compute_early_ranking_loss(prefix_logits, labels, mode, margin, score)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    grad_clip_norm=1.0,
    amp_enabled=False,
    scaler=None,
    non_blocking=False,
    early_loss=None,
    step_loss=None,
    consistency_loss=None,
    negative_early_penalty=None,
    early_ranking_loss=None,
):
    model.train()
    all_logits, all_labels = [], []
    total_loss = 0.0
    early_loss_cfg = _normalize_early_loss_config(early_loss)
    step_loss_cfg = _normalize_step_loss_config(step_loss)
    consistency_loss_cfg = _normalize_consistency_loss_config(consistency_loss)
    negative_early_penalty_cfg = _normalize_negative_early_penalty_config(
        negative_early_penalty
    )
    early_ranking_loss_cfg = _normalize_early_ranking_loss_config(early_ranking_loss)

    pbar = tqdm(loader, desc="train", unit="batch", leave=False)
    for batch in pbar:
        videos, mask, labels = _unpack_batch(batch)
        videos = videos.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        if mask is not None:
            mask = mask.to(device, non_blocking=non_blocking)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            model_output = model(videos, mask)
            logits = extract_final_logits(model_output)
            loss = criterion(logits, labels)
            moe_aux_loss = extract_moe_aux_loss(model_output)
            if moe_aux_loss is not None:
                loss = loss + moe_aux_loss
            if step_loss_cfg["enabled"]:
                if not isinstance(model_output, dict) or "step_logits" not in model_output:
                    raise ValueError("step_loss requires model output with 'step_logits'")
                if step_loss_cfg["positions"]:
                    effective_mask = mask
                    if effective_mask is None:
                        effective_mask = torch.ones(
                            videos.size(0),
                            videos.size(1),
                            dtype=torch.bool,
                            device=videos.device,
                        )
                    step_logits = model_output["step_logits"]
                    step_indices = build_step_loss_indices(
                        effective_mask,
                        step_loss_cfg["positions"],
                    )
                    batch_idx = torch.arange(videos.size(0), device=videos.device).unsqueeze(1)
                    selected_logits = step_logits[batch_idx, step_indices]
                    flat_logits = selected_logits.reshape(-1, selected_logits.size(-1))
                    flat_labels = labels.unsqueeze(1).expand_as(step_indices).reshape(-1)
                    loss = loss + criterion(flat_logits, flat_labels) * step_loss_cfg["alpha"]
        batch_loss = loss.detach()

        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if early_loss_cfg["enabled"] and mask is not None and early_loss_cfg["prefix_ratios"]:
            prefix_weight = early_loss_cfg["alpha"] / len(early_loss_cfg["prefix_ratios"])
            for ratio in early_loss_cfg["prefix_ratios"]:
                prefix_mask = build_prefix_mask(mask, ratio)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    prefix_output = model(videos, prefix_mask)
                    prefix_logits = extract_final_logits(prefix_output)
                    prefix_loss = criterion(prefix_logits, labels) * prefix_weight
                    prefix_moe_aux_loss = extract_moe_aux_loss(prefix_output)
                    if prefix_moe_aux_loss is not None:
                        prefix_loss = prefix_loss + prefix_moe_aux_loss
                batch_loss = batch_loss + prefix_loss.detach()
                if amp_enabled and scaler is not None:
                    scaler.scale(prefix_loss).backward()
                else:
                    prefix_loss.backward()

        if (
            consistency_loss_cfg["enabled"]
            and mask is not None
            and consistency_loss_cfg["prefix_ratios"]
        ):
            temperature = consistency_loss_cfg["temperature"]
            prefix_weight = (
                consistency_loss_cfg["alpha"]
                / len(consistency_loss_cfg["prefix_ratios"])
            )
            teacher_probs = torch.softmax(logits.detach() / temperature, dim=-1)
            for ratio in consistency_loss_cfg["prefix_ratios"]:
                prefix_mask = build_prefix_mask(mask, ratio)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    prefix_output = model(videos, prefix_mask)
                    prefix_logits = extract_final_logits(prefix_output)
                    prefix_log_probs = torch.log_softmax(prefix_logits / temperature, dim=-1)
                    consistency = torch.nn.functional.kl_div(
                        prefix_log_probs,
                        teacher_probs,
                        reduction="batchmean",
                    )
                    consistency = consistency * (temperature ** 2) * prefix_weight
                    prefix_moe_aux_loss = extract_moe_aux_loss(prefix_output)
                    if prefix_moe_aux_loss is not None:
                        consistency = consistency + prefix_moe_aux_loss
                batch_loss = batch_loss + consistency.detach()
                if amp_enabled and scaler is not None:
                    scaler.scale(consistency).backward()
                else:
                    consistency.backward()

        if (
            negative_early_penalty_cfg["enabled"]
            and mask is not None
            and negative_early_penalty_cfg["prefix_ratios"]
        ):
            prefix_weight = (
                negative_early_penalty_cfg["alpha"]
                / len(negative_early_penalty_cfg["prefix_ratios"])
            )
            for ratio in negative_early_penalty_cfg["prefix_ratios"]:
                prefix_mask = build_prefix_mask(mask, ratio)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    prefix_output = model(videos, prefix_mask)
                    prefix_logits = extract_final_logits(prefix_output)
                    penalty = negative_early_penalty_loss(
                        prefix_logits,
                        labels,
                        negative_early_penalty_cfg["margin"],
                    )
                    penalty = penalty * prefix_weight
                    prefix_moe_aux_loss = extract_moe_aux_loss(prefix_output)
                    if prefix_moe_aux_loss is not None:
                        penalty = penalty + prefix_moe_aux_loss
                batch_loss = batch_loss + penalty.detach()
                if amp_enabled and scaler is not None:
                    scaler.scale(penalty).backward()
                else:
                    penalty.backward()

        if (
            early_ranking_loss_cfg["enabled"]
            and mask is not None
            and early_ranking_loss_cfg["prefix_ratios"]
        ):
            prefix_weight = (
                early_ranking_loss_cfg["weight"]
                / len(early_ranking_loss_cfg["prefix_ratios"])
            )
            for ratio in early_ranking_loss_cfg["prefix_ratios"]:
                prefix_mask = build_prefix_mask(mask, ratio)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    prefix_output = model(videos, prefix_mask)
                    prefix_logits = extract_final_logits(prefix_output)
                    ranking = compute_early_ranking_loss(
                        prefix_logits,
                        labels,
                        mode=early_ranking_loss_cfg["mode"],
                        margin=early_ranking_loss_cfg["margin"],
                        score=early_ranking_loss_cfg["score"],
                    )
                    ranking = ranking * prefix_weight
                    prefix_moe_aux_loss = extract_moe_aux_loss(prefix_output)
                    if prefix_moe_aux_loss is not None:
                        ranking = ranking + prefix_moe_aux_loss
                batch_loss = batch_loss + ranking.detach()
                if amp_enabled and scaler is not None:
                    scaler.scale(ranking).backward()
                else:
                    ranking.backward()

        if amp_enabled and scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        total_loss += batch_loss
        all_logits.append(logits.detach())
        all_labels.append(labels)
        pbar.set_postfix(loss=f"{batch_loss.item():.4f}")

    # 单次 GPU→CPU 同步，不在每个 batch 做 .cpu() 和 .item()
    logits_cat = torch.cat(all_logits, dim=0).cpu()
    labels_cat = torch.cat(all_labels, dim=0).cpu()
    avg_loss = (total_loss / max(len(loader), 1)).item()
    metrics = evaluate_static(logits_cat, labels_cat)
    return {
        "loss": avg_loss,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }


def validate_one_epoch(model, loader, criterion, device, amp_enabled=False, non_blocking=False):
    model.eval()
    all_logits, all_labels = [], []
    total_loss = 0.0

    with torch.no_grad():
        pbar = tqdm(loader, desc="val", unit="batch", leave=False)
        for batch in pbar:
            videos, mask, labels = _unpack_batch(batch)
            videos = videos.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            if mask is not None:
                mask = mask.to(device, non_blocking=non_blocking)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                logits = extract_final_logits(model(videos, mask))
                loss = criterion(logits, labels)

            total_loss += loss.detach()
            all_logits.append(logits)
            all_labels.append(labels)
            pbar.set_postfix(loss=f"{loss.detach().item():.4f}")

    logits_cat = torch.cat(all_logits, dim=0).cpu()
    labels_cat = torch.cat(all_labels, dim=0).cpu()
    avg_loss = (total_loss / max(len(loader), 1)).item()
    metrics = evaluate_static(logits_cat, labels_cat)
    return {
        "loss": avg_loss,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }
