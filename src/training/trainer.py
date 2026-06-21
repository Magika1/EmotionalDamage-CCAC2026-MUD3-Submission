import random
import subprocess
import time
import csv
from dataclasses import fields
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import BatchSampler, DataLoader, WeightedRandomSampler

from src.data.dataset import create_dataloaders
from src.evaluation.evaluator import evaluate_early
from src.evaluation.interfaces import EarlyEvalInput
from src.models.model import build_model
from src.training.collate import collate_user_batch, collate_user_batch_with_augmentation
from src.training.loop import extract_final_logits, train_one_epoch, validate_one_epoch
from src.utils.config import ModelConfig
from src.utils.io import append_metrics_csv, ensure_dir, plot_metrics_curves, write_json


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
        return out if out else "unknown"
    except Exception:
        return "unknown"


def _get_device_info(device: str) -> dict:
    info = {"requested_device": device, "torch_cuda_available": torch.cuda.is_available()}
    if device.startswith("cuda") and torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    return info


def _initial_best_metric(selection_metric: str) -> float:
    if selection_metric in {"val_f1", "val_f1_latency"}:
        return -1.0
    if selection_metric == "val_erde10":
        return float("inf")
    raise ValueError(f"Unknown selection_metric: {selection_metric}")


def _is_better_checkpoint(
    selection_metric: str,
    current: float,
    best: float,
    min_delta: float,
) -> bool:
    if selection_metric in {"val_f1", "val_f1_latency"}:
        return current > best + min_delta
    if selection_metric == "val_erde10":
        return current < best - min_delta
    raise ValueError(f"Unknown selection_metric: {selection_metric}")


def _extract_selection_metric(
    selection_metric: str,
    val_m: dict,
    val_early_metadata: dict | None,
) -> float:
    if selection_metric == "val_f1":
        return float(val_m["f1"])
    if val_early_metadata is None:
        raise ValueError(
            f"selection_metric={selection_metric} requires validation early metrics"
        )
    if selection_metric == "val_f1_latency":
        return float(val_early_metadata["f1_latency"])
    if selection_metric == "val_erde10":
        return float(val_early_metadata["erde10"])
    raise ValueError(f"Unknown selection_metric: {selection_metric}")


def _extract_labels(dataset) -> np.ndarray:
    labels = getattr(dataset, "labels_arr", None)
    if labels is not None:
        return np.asarray(labels, dtype=np.int64)
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


def _compute_class_weights(dataset, num_classes: int = 2) -> np.ndarray:
    labels = _extract_labels(dataset)
    if labels.size == 0:
        return np.ones(num_classes, dtype=np.float32)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    total = float(labels.size)
    denom = num_classes * counts
    weights = np.divide(total, denom, out=np.zeros_like(counts), where=counts > 0)
    return weights.astype(np.float32)


def _normalize_sequence_augmentation_config(sequence_augmentation: dict | None) -> dict:
    if (
        not isinstance(sequence_augmentation, dict)
        or not sequence_augmentation.get("enabled", False)
    ):
        return {"enabled": False}
    return dict(sequence_augmentation)


def _normalize_sampler_config(sampler_config: dict | None) -> dict:
    if not isinstance(sampler_config, dict) or not sampler_config.get("enabled", False):
        return {"enabled": False}
    return dict(sampler_config)


def _normalize_batch_sampler_config(batch_sampler_config: dict | None) -> dict:
    if (
        not isinstance(batch_sampler_config, dict)
        or not batch_sampler_config.get("enabled", False)
    ):
        return {"enabled": False}
    return dict(batch_sampler_config)


class BalancedPairBatchSampler(BatchSampler):
    def __init__(
        self,
        labels,
        positives_per_batch: int,
        negatives_per_batch: int,
        num_batches: int,
        seed: int,
        drop_last: bool = False,
    ):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.positives_per_batch = int(positives_per_batch)
        self.negatives_per_batch = int(negatives_per_batch)
        self.batch_size = self.positives_per_batch + self.negatives_per_batch
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        if self.positives_per_batch <= 0 or self.negatives_per_batch <= 0:
            raise ValueError("balanced_pair batch sampler requires positive counts")
        if self.batch_size <= 0:
            raise ValueError("balanced_pair batch sampler requires non-empty batches")

        self.pos_indices = np.flatnonzero(self.labels == 1)
        self.neg_indices = np.flatnonzero(self.labels == 0)
        if self.pos_indices.size == 0 or self.neg_indices.size == 0:
            raise ValueError("balanced_pair batch sampler requires both classes")
        if self.num_batches <= 0:
            raise ValueError("balanced_pair batch sampler requires at least one batch")

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.num_batches):
            pos = rng.choice(
                self.pos_indices,
                size=self.positives_per_batch,
                replace=True,
            )
            neg = rng.choice(
                self.neg_indices,
                size=self.negatives_per_batch,
                replace=True,
            )
            batch = np.concatenate([pos, neg]).astype(np.int64)
            rng.shuffle(batch)
            yield batch.tolist()

    def __len__(self):
        return self.num_batches


def _load_hard_negative_user_ids(path: str | Path) -> set[str]:
    hard_negative_ids: set[str] = set()
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row.get("label", -1)) == 0 and row.get("outcome") == "FP":
                hard_negative_ids.add(row["user_id"])
    return hard_negative_ids


def build_train_sampler(dataset, sampler_config: dict | None, seed: int):
    cfg = _normalize_sampler_config(sampler_config)
    if not cfg["enabled"]:
        return None
    if cfg.get("mode") != "hard_negative":
        raise ValueError(f"Unknown sampler mode: {cfg.get('mode')}")

    path = cfg.get("hard_negative_path")
    if not path:
        template = cfg.get("hard_negative_path_template")
        if not template:
            raise ValueError("hard_negative sampler requires hard_negative_path or template")
        path = str(template).format(seed=seed)

    hard_negative_ids = _load_hard_negative_user_ids(path)
    default_weight = float(cfg.get("default_weight", 1.0))
    hard_weight = float(cfg.get("hard_negative_weight", 3.0))
    user_names = getattr(dataset, "user_names", None)
    if user_names is None:
        raise ValueError("hard_negative sampler requires dataset.user_names")
    weights = [
        hard_weight if user_id in hard_negative_ids else default_weight
        for user_id in user_names
    ]
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )


def build_train_batch_sampler(
    dataset,
    batch_sampler_config: dict | None,
    seed: int,
    batch_size: int,
):
    cfg = _normalize_batch_sampler_config(batch_sampler_config)
    if not cfg["enabled"]:
        return None
    if cfg.get("mode") != "balanced_pair":
        raise ValueError(f"Unknown batch sampler mode: {cfg.get('mode')}")

    positives_per_batch = int(cfg.get("positives_per_batch", batch_size // 2))
    negatives_per_batch = int(
        cfg.get("negatives_per_batch", batch_size - positives_per_batch)
    )
    effective_batch_size = positives_per_batch + negatives_per_batch
    if effective_batch_size != int(batch_size):
        raise ValueError(
            "balanced_pair positives_per_batch + negatives_per_batch "
            "must equal batch_size"
        )
    drop_last = bool(cfg.get("drop_last", False))
    if drop_last:
        num_batches = len(dataset) // effective_batch_size
    else:
        num_batches = int(np.ceil(len(dataset) / effective_batch_size))
    labels = _extract_labels(dataset)
    return BalancedPairBatchSampler(
        labels=labels,
        positives_per_batch=positives_per_batch,
        negatives_per_batch=negatives_per_batch,
        num_batches=num_batches,
        seed=seed,
        drop_last=drop_last,
    )


def _get_dataset_video_count(dataset, user_id: str, index: int) -> int | None:
    user_features = getattr(dataset, "user_features", None)
    if user_features is not None and index < len(user_features):
        return len(user_features[index])

    features = getattr(dataset, "features", None)
    if features is not None:
        try:
            return len(features[user_id])
        except (KeyError, TypeError):
            return None

    return None


def _batch_user_ids_in_collated_order(
    dataset,
    dataset_user_ids: list[str],
    offset: int,
    batch_size: int,
    sort_by_length: bool,
) -> list[str]:
    indexed_user_ids = []
    video_counts = []
    sortable = bool(dataset_user_ids and sort_by_length)
    for i in range(batch_size):
        dataset_idx = offset + i
        uid = dataset_user_ids[dataset_idx] if dataset_idx < len(dataset_user_ids) else f"user_{dataset_idx}"
        indexed_user_ids.append((i, uid))
        if sortable:
            count = _get_dataset_video_count(dataset, uid, dataset_idx)
            sortable = count is not None
            video_counts.append(count)

    if not sortable:
        return [uid for _, uid in indexed_user_ids]

    return [
        uid
        for _, uid in sorted(
            indexed_user_ids,
            key=lambda item: video_counts[item[0]],
            reverse=True,
        )
    ]


def _build_early_eval_input(
    model,
    loader,
    device: str,
    amp_enabled: bool,
    non_blocking: bool,
) -> EarlyEvalInput:
    model.eval()
    dataset = loader.dataset
    dataset_user_ids = list(getattr(dataset, "user_names", []))
    user_ids: list[str] = []
    user_video_logits: list[torch.Tensor] = []
    labels_out: list[int] = []
    offset = 0

    with torch.inference_mode():
        for batch in loader:
            videos, mask, labels = batch
            videos = videos.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            if mask is not None:
                mask = mask.to(device, non_blocking=non_blocking)
            batch_size = int(videos.shape[0])
            max_videos = int(videos.shape[1])
            n_videos = (
                mask.sum(dim=1).to(dtype=torch.long)
                if mask is not None
                else torch.full((batch_size,), max_videos, dtype=torch.long, device=videos.device)
            )

            logits_lists = [[] for _ in range(batch_size)]
            batch_user_ids = _batch_user_ids_in_collated_order(
                dataset,
                dataset_user_ids,
                offset,
                batch_size,
                getattr(loader, "collate_fn", None) is collate_user_batch,
            )
            for i, uid in enumerate(batch_user_ids):
                user_ids.append(uid)
                labels_out.append(int(labels[i].item()))

            direct_step_enabled = bool(
                getattr(getattr(model, "config", None), "sequence_output_enabled", False)
            )
            if direct_step_enabled:
                n_videos_cpu = n_videos.detach().cpu()
                active_idx = torch.nonzero(n_videos > 0, as_tuple=False).squeeze(1)
                step_logits_cpu = None
                active_positions: dict[int, int] = {}
                if active_idx.numel() > 0:
                    active_videos = videos.index_select(0, active_idx)
                    active_mask = mask.index_select(0, active_idx) if mask is not None else None
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=amp_enabled,
                    ):
                        direct_output = model(active_videos, active_mask)
                    if not isinstance(direct_output, dict) or "step_logits" not in direct_output:
                        raise ValueError("sequence_output_enabled model must return 'step_logits'")
                    step_logits_cpu = direct_output["step_logits"].detach().cpu()
                    active_positions = {idx: pos for pos, idx in enumerate(active_idx.tolist())}

                for i in range(batch_size):
                    n = int(n_videos_cpu[i].item())
                    if n == 0:
                        num_classes = int(step_logits_cpu.shape[-1]) if step_logits_cpu is not None else 2
                        user_video_logits.append(torch.empty((0, num_classes), dtype=torch.float32))
                    else:
                        user_video_logits.append(step_logits_cpu[active_positions[i], :n])
                offset += batch_size
                continue

            max_k = int(n_videos.max().item()) if batch_size > 0 else 0
            for k in range(1, max_k + 1):
                active_idx = torch.nonzero(n_videos >= k, as_tuple=False).squeeze(1)
                if active_idx.numel() == 0:
                    continue
                v_prefix = videos.index_select(0, active_idx)[:, :k]
                m_prefix = mask.index_select(0, active_idx)[:, :k] if mask is not None else None
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    logits = extract_final_logits(model(v_prefix, m_prefix))
                logits_cpu = logits.detach().cpu()
                for j, local_idx in enumerate(active_idx.tolist()):
                    logits_lists[local_idx].append(logits_cpu[j])

            for i in range(batch_size):
                if logits_lists[i]:
                    user_video_logits.append(torch.stack(logits_lists[i], dim=0))
                else:
                    user_video_logits.append(torch.empty((0, 2), dtype=torch.float32))
            offset += batch_size

    return EarlyEvalInput(
        user_ids=user_ids,
        user_video_logits=user_video_logits,
        labels=torch.tensor(labels_out, dtype=torch.long),
    )


def train_single_seed(
    seed: int,
    output_dir,
    max_epochs: int,
    patience: int,
    min_delta: float,
    batch_size: int,
    num_workers: int,
    device: str,
    data_dir: str,
    grad_clip_norm: float = 1.0,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    pin_memory: bool = False,
    amp_enabled: bool = False,
    tf32_enabled: bool = False,
    cudnn_benchmark: bool = False,
    early_eval_enabled: bool = False,
    early_policy: dict | None = None,
    early_loss: dict | None = None,
    step_loss: dict | None = None,
    consistency_loss: dict | None = None,
    negative_early_penalty: dict | None = None,
    early_ranking_loss: dict | None = None,
    sequence_augmentation: dict | None = None,
    sampler_config: dict | None = None,
    batch_sampler_config: dict | None = None,
    selection_metric: str = "val_f1",
    model_config: dict | None = None,
):
    _set_seed(seed)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    use_cuda = device.startswith("cuda")
    amp_enabled = bool(amp_enabled and use_cuda and torch.cuda.is_available())
    non_blocking = bool(pin_memory and use_cuda)
    if use_cuda and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32_enabled)
        torch.backends.cudnn.allow_tf32 = bool(tf32_enabled)

    out_dir = ensure_dir(Path(output_dir) / f"seed_{seed}")
    train_ds, val_ds, test_ds, _ = create_dataloaders(data_dir=data_dir)
    sequence_augmentation_cfg = _normalize_sequence_augmentation_config(sequence_augmentation)
    sampler_cfg = _normalize_sampler_config(sampler_config)
    batch_sampler_cfg = _normalize_batch_sampler_config(batch_sampler_config)
    if sampler_cfg["enabled"] and batch_sampler_cfg["enabled"]:
        raise ValueError("sampler and batch_sampler cannot both be enabled")
    train_sampler = build_train_sampler(train_ds, sampler_cfg, seed)
    train_batch_sampler = build_train_batch_sampler(
        train_ds,
        batch_sampler_cfg,
        seed,
        batch_size,
    )
    train_collate_fn = collate_user_batch
    if sequence_augmentation_cfg["enabled"]:
        train_collate_fn = partial(
            collate_user_batch_with_augmentation,
            sequence_augmentation=sequence_augmentation_cfg,
        )

    train_loader_kwargs = {
        "dataset": train_ds,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": train_collate_fn,
    }
    if train_batch_sampler is not None:
        train_loader_kwargs["batch_sampler"] = train_batch_sampler
    else:
        train_loader_kwargs.update(
            {
                "batch_size": batch_size,
                "shuffle": train_sampler is None,
                "sampler": train_sampler,
            }
        )
    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_user_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_user_batch,
    )

    model_cfg = model_config or {}
    valid_keys = {f.name for f in fields(ModelConfig)}
    model_cfg = {k: v for k, v in model_cfg.items() if k in valid_keys}
    model = build_model(ModelConfig(**model_cfg)).to(device)
    class_weights = _compute_class_weights(train_ds, num_classes=2)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_metric = _initial_best_metric(selection_metric)
    best_f1 = -1.0
    best_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": -1.0}
    best_epoch = -1
    bad_epochs = 0
    start = time.time()
    metrics_csv = out_dir / "metrics.csv"
    early_selection_enabled = selection_metric in {"val_f1_latency", "val_erde10"}
    if early_selection_enabled and not early_eval_enabled:
        raise ValueError(
            f"selection_metric={selection_metric} requires early_eval_enabled=True"
        )

    print(f"\n=== seed={seed}  epochs={max_epochs}  patience={patience}  "
          f"selection_metric={selection_metric} ===")
    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()
        train_m = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            grad_clip_norm=grad_clip_norm,
            amp_enabled=amp_enabled,
            scaler=scaler,
            non_blocking=non_blocking,
            early_loss=early_loss,
            step_loss=step_loss,
            consistency_loss=consistency_loss,
            negative_early_penalty=negative_early_penalty,
            early_ranking_loss=early_ranking_loss,
        )
        val_m = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
            amp_enabled=amp_enabled,
            non_blocking=non_blocking,
        )
        val_early_metadata = None
        if early_selection_enabled:
            val_early_input_for_selection = _build_early_eval_input(
                model,
                val_loader,
                device=device,
                amp_enabled=amp_enabled,
                non_blocking=non_blocking,
            )
            val_early_for_selection = evaluate_early(
                val_early_input_for_selection,
                policy=early_policy,
            )
            val_early_metadata = val_early_for_selection.metadata
        current_metric = _extract_selection_metric(
            selection_metric,
            val_m,
            val_early_metadata,
        )
        append_metrics_csv(
            metrics_csv,
            {
                "epoch": epoch,
                "train_loss": train_m["loss"],
                "train_acc": train_m["accuracy"],
                "train_f1": train_m["f1"],
                "val_loss": val_m["loss"],
                "val_acc": val_m["accuracy"],
                "val_f1": val_m["f1"],
                "val_f1_latency": (
                    val_early_metadata["f1_latency"] if val_early_metadata is not None else None
                ),
                "val_erde10": (
                    val_early_metadata["erde10"] if val_early_metadata is not None else None
                ),
                "selection_metric": current_metric,
            },
        )

        torch.save({"epoch": epoch, "model_state": model.state_dict()}, out_dir / "last.pt")
        is_best = _is_better_checkpoint(selection_metric, current_metric, best_metric, min_delta)
        best_marker = " *" if is_best else ""
        elapsed_s = time.time() - epoch_start
        print(
            f"epoch {epoch:3d}/{max_epochs} | "
            f"train: loss={train_m['loss']:.4f} acc={train_m['accuracy']:.3f} f1={train_m['f1']:.3f} | "
            f"val: loss={val_m['loss']:.4f} acc={val_m['accuracy']:.3f} f1={val_m['f1']:.3f} | "
            f"best {selection_metric}={best_metric:.4f}{best_marker} | "
            f"{elapsed_s:.1f}s"
        )
        if is_best:
            best_metric = current_metric
            best_f1 = val_m["f1"]
            best_metrics = {
                "accuracy": val_m["accuracy"],
                "precision": val_m["precision"],
                "recall": val_m["recall"],
                "f1": val_m["f1"],
            }
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, out_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping at epoch {epoch} (patience={patience})")
                break

    best_ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state"])
    test_m = validate_one_epoch(
        model,
        test_loader,
        criterion,
        device,
        amp_enabled=amp_enabled,
        non_blocking=non_blocking,
    )

    val_early = None
    test_early = None
    if early_eval_enabled:
        val_early_input = _build_early_eval_input(
            model,
            val_loader,
            device=device,
            amp_enabled=amp_enabled,
            non_blocking=non_blocking,
        )
        test_early_input = _build_early_eval_input(
            model,
            test_loader,
            device=device,
            amp_enabled=amp_enabled,
            non_blocking=non_blocking,
        )
        val_early = evaluate_early(val_early_input, policy=early_policy)
        test_early = evaluate_early(test_early_input, policy=early_policy)

    summary = {
        "seed": seed,
        "device": device,
        "device_info": _get_device_info(device),
        "git_commit": _get_git_commit_short(),
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "accuracy": best_metrics["accuracy"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1": best_metrics["f1"],
        "test_accuracy": test_m["accuracy"],
        "test_precision": test_m["precision"],
        "test_recall": test_m["recall"],
        "test_f1": test_m["f1"],
        "test_f1_latency": (
            float(test_early.metadata["f1_latency"]) if test_early is not None else None
        ),
        "test_erde5": float(test_early.metadata["erde5"]) if test_early is not None else None,
        "test_erde10": (
            float(test_early.metadata["erde10"]) if test_early is not None else None
        ),
        "class_weights": [float(x) for x in class_weights.tolist()],
        "duration_sec": time.time() - start,
        "early_eval_enabled": bool(early_eval_enabled),
        "early_loss_config": early_loss or {"enabled": False},
        "step_loss_config": step_loss or {"enabled": False},
        "consistency_loss_config": consistency_loss or {"enabled": False},
        "negative_early_penalty_config": negative_early_penalty or {"enabled": False},
        "early_ranking_loss_config": early_ranking_loss or {"enabled": False},
        "sequence_augmentation_config": sequence_augmentation_cfg,
        "sampler_config": sampler_cfg,
        "batch_sampler_config": batch_sampler_cfg,
        "selection_metric": selection_metric,
        "best_selection_metric": float(best_metric),
        "early_policy_name": (
            test_early.metadata.get("policy") if test_early is not None else None
        ),
        "early_metrics": (
            {
                "val": val_early.metadata,
                "test": test_early.metadata,
            }
            if (val_early is not None and test_early is not None)
            else None
        ),
    }
    write_json(out_dir / "summary.json", summary)
    plot_metrics_curves(metrics_csv, out_dir / "curves.png")

    print(
        f"--- seed={seed} done ---\n"
        f"best_epoch={best_epoch}  val_f1={best_f1:.4f}  "
        f"test_acc={test_m['accuracy']:.4f}  test_f1={test_m['f1']:.4f}"
        + (
            f"  test_f1_latency={summary['test_f1_latency']:.4f}"
            if summary.get("test_f1_latency") is not None
            else ""
        )
        + (
            f"  test_erde10={summary['test_erde10']:.4f}"
            if summary.get("test_erde10") is not None
            else ""
        )
        + f"  duration={summary['duration_sec']:.1f}s"
    )
    return summary
