import multiprocessing
import statistics
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from src.training.trainer import train_single_seed
from src.utils.io import ensure_dir, write_json


def aggregate_seed_summaries(summaries: list[dict], failed_seeds: list[int]) -> dict:
    f1 = [s["best_val_f1"] for s in summaries]
    required = [
        "accuracy",
        "precision",
        "recall",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
    ]
    for metric in required:
        missing = [s.get("seed", "unknown") for s in summaries if metric not in s]
        if missing:
            raise ValueError(f"Missing '{metric}' in seed summaries: {missing}")

    acc = [s["accuracy"] for s in summaries]
    precision = [s["precision"] for s in summaries]
    recall = [s["recall"] for s in summaries]
    test_acc = [s["test_accuracy"] for s in summaries]
    test_precision = [s["test_precision"] for s in summaries]
    test_recall = [s["test_recall"] for s in summaries]
    test_f1 = [s["test_f1"] for s in summaries]
    out = {
        "num_success": len(summaries),
        "num_failed": len(failed_seeds),
        "failed_seeds": failed_seeds,
        "f1_mean": statistics.mean(f1) if f1 else 0.0,
        "f1_std": statistics.pstdev(f1) if len(f1) > 1 else 0.0,
        "acc_mean": statistics.mean(acc) if acc else 0.0,
        "acc_std": statistics.pstdev(acc) if len(acc) > 1 else 0.0,
        "precision_mean": statistics.mean(precision) if precision else 0.0,
        "precision_std": statistics.pstdev(precision) if len(precision) > 1 else 0.0,
        "recall_mean": statistics.mean(recall) if recall else 0.0,
        "recall_std": statistics.pstdev(recall) if len(recall) > 1 else 0.0,
        "test_acc_mean": statistics.mean(test_acc) if test_acc else 0.0,
        "test_acc_std": statistics.pstdev(test_acc) if len(test_acc) > 1 else 0.0,
        "test_precision_mean": statistics.mean(test_precision) if test_precision else 0.0,
        "test_precision_std": (
            statistics.pstdev(test_precision) if len(test_precision) > 1 else 0.0
        ),
        "test_recall_mean": statistics.mean(test_recall) if test_recall else 0.0,
        "test_recall_std": statistics.pstdev(test_recall) if len(test_recall) > 1 else 0.0,
        "test_f1_mean": statistics.mean(test_f1) if test_f1 else 0.0,
        "test_f1_std": statistics.pstdev(test_f1) if len(test_f1) > 1 else 0.0,
    }
    early_keys = ["test_f1_latency", "test_erde5", "test_erde10"]
    has_early = bool(summaries) and all(
        all(k in s and s[k] is not None for k in early_keys) for s in summaries
    )
    if has_early:
        test_f1_latency = [s["test_f1_latency"] for s in summaries]
        test_erde5 = [s["test_erde5"] for s in summaries]
        test_erde10 = [s["test_erde10"] for s in summaries]
        out.update(
            {
                "test_f1_latency_mean": (
                    statistics.mean(test_f1_latency) if test_f1_latency else 0.0
                ),
                "test_f1_latency_std": (
                    statistics.pstdev(test_f1_latency) if len(test_f1_latency) > 1 else 0.0
                ),
                "test_erde5_mean": statistics.mean(test_erde5) if test_erde5 else 0.0,
                "test_erde5_std": statistics.pstdev(test_erde5) if len(test_erde5) > 1 else 0.0,
                "test_erde10_mean": statistics.mean(test_erde10) if test_erde10 else 0.0,
                "test_erde10_std": (
                    statistics.pstdev(test_erde10) if len(test_erde10) > 1 else 0.0
                ),
            }
        )
    if summaries:
        out["early_ranking_loss_config"] = summaries[0].get(
            "early_ranking_loss_config", {"enabled": False}
        )
        out["batch_sampler_config"] = summaries[0].get(
            "batch_sampler_config", {"enabled": False}
        )
    return out


def _normalize_gpus(gpus: list) -> list[str]:
    result = []
    for g in gpus:
        if isinstance(g, int):
            result.append(f"cuda:{g}")
        elif isinstance(g, str):
            result.append(g if g.startswith("cuda:") else f"cuda:{g}")
        else:
            raise TypeError(f"Invalid GPU spec: {g!r}, expected int or str")
    return result


def _train_seed_worker(seed: int, output_dir: str, resolved_cfg: dict):
    """Module-level worker for parallel seed training (required by spawn)."""
    try:
        train_cfg = resolved_cfg["train"]
        runtime_cfg = resolved_cfg["runtime"]
        data_cfg = resolved_cfg["data"]

        from src.training.trainer import train_single_seed

        summary = train_single_seed(
            seed=seed,
            output_dir=output_dir,
            max_epochs=train_cfg["max_epochs"],
            patience=train_cfg["patience"],
            min_delta=train_cfg["min_delta"],
            batch_size=train_cfg["batch_size"],
            num_workers=runtime_cfg["num_workers"],
            device=runtime_cfg["device"],
            data_dir=data_cfg["data_dir"],
            grad_clip_norm=train_cfg["grad_clip_norm"],
            early_loss=train_cfg["early_loss"],
            step_loss=train_cfg["step_loss"],
            consistency_loss=train_cfg["consistency_loss"],
            negative_early_penalty=train_cfg["negative_early_penalty"],
            early_ranking_loss=train_cfg["early_ranking_loss"],
            sequence_augmentation=train_cfg["sequence_augmentation"],
            sampler_config=train_cfg["sampler"],
            batch_sampler_config=train_cfg["batch_sampler"],
            selection_metric=train_cfg["selection_metric"],
            lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
            pin_memory=runtime_cfg["pin_memory"],
            amp_enabled=runtime_cfg["amp_enabled"],
            tf32_enabled=runtime_cfg["tf32_enabled"],
            cudnn_benchmark=runtime_cfg["cudnn_benchmark"],
            early_eval_enabled=runtime_cfg["early_eval_enabled"],
            early_policy=runtime_cfg["early_policy"],
            model_config=resolved_cfg["model"],
        )
        return (seed, summary, None)
    except Exception:
        return (seed, None, traceback.format_exc())


def _resolve_config(config: dict, seed: int) -> dict:
    train_cfg = config.get("train", {})
    runtime_cfg = config.get("runtime", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    return {
        "data": {
            "data_dir": data_cfg.get("data_dir", "dataset/"),
        },
        "model": model_cfg,
        "train": {
            "batch_size": train_cfg.get("batch_size", 8),
            "max_epochs": train_cfg.get("max_epochs", 30),
            "lr": train_cfg.get("lr", 1e-4),
            "weight_decay": train_cfg.get("weight_decay", 0.0),
            "patience": train_cfg.get("patience", 5),
            "min_delta": train_cfg.get("min_delta", 1e-4),
            "grad_clip_norm": train_cfg.get("grad_clip_norm", 1.0),
            "early_loss": train_cfg.get("early_loss", {"enabled": False}),
            "step_loss": train_cfg.get("step_loss", {"enabled": False}),
            "consistency_loss": train_cfg.get("consistency_loss", {"enabled": False}),
            "negative_early_penalty": train_cfg.get(
                "negative_early_penalty", {"enabled": False}
            ),
            "early_ranking_loss": train_cfg.get(
                "early_ranking_loss", {"enabled": False}
            ),
            "sequence_augmentation": train_cfg.get(
                "sequence_augmentation", {"enabled": False}
            ),
            "sampler": train_cfg.get("sampler", {"enabled": False}),
            "batch_sampler": train_cfg.get("batch_sampler", {"enabled": False}),
            "selection_metric": train_cfg.get("selection_metric", "val_f1"),
            "seeds": train_cfg.get("seeds", [42, 123, 456]),
            "min_success_seeds": train_cfg.get("min_success_seeds", 2),
            "current_seed": seed,
        },
        "runtime": {
            "device": runtime_cfg.get("device", "cuda"),
            "num_workers": runtime_cfg.get("num_workers", 4),
            "pin_memory": runtime_cfg.get("pin_memory", False),
            "amp_enabled": runtime_cfg.get("amp_enabled", False),
            "tf32_enabled": runtime_cfg.get("tf32_enabled", False),
            "cudnn_benchmark": runtime_cfg.get("cudnn_benchmark", False),
            "early_eval_enabled": runtime_cfg.get("early_eval_enabled", False),
            "early_policy": runtime_cfg.get("early_policy", {"mode": "argmax_depressed"}),
            "output_dir": runtime_cfg.get("output_dir", "outputs/phase3"),
        },
    }


def run_multi_seed(config: dict) -> dict:
    out_dir = ensure_dir(Path(config["runtime"]["output_dir"]))
    seeds = config["train"]["seeds"]
    n_seeds = len(seeds)
    parallel_gpus = config["runtime"].get("parallel_gpus")

    # --- parallel mode ---
    if parallel_gpus:
        gpus = _normalize_gpus(parallel_gpus)
        n_gpus = len(gpus)
        if n_gpus == 0:
            raise ValueError("parallel_gpus must contain at least one GPU")
        print(f"parallel mode: {n_seeds} seeds on {n_gpus} GPUs ({gpus})")

        # Pre-write resolved configs for each seed
        seed_configs: list[tuple[int, dict]] = []
        for i, seed in enumerate(seeds):
            resolved_cfg = _resolve_config(config, seed)
            resolved_cfg["runtime"]["device"] = gpus[i % n_gpus]
            resolved_cfg["runtime"]["_assigned_gpu"] = gpus[i % n_gpus]
            seed_dir = ensure_dir(out_dir / f"seed_{seed}")
            with (seed_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
                yaml.safe_dump(resolved_cfg, f, sort_keys=False, allow_unicode=False)
            seed_configs.append((seed, resolved_cfg))
            print(f"seed {seed} -> {gpus[i % n_gpus]}")

        ctx = multiprocessing.get_context("fork")
        summaries, failed = [], []
        with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as executor:
            futures = {
                executor.submit(_train_seed_worker, seed, str(out_dir), cfg): seed
                for seed, cfg in seed_configs
            }
            for future in futures:
                seed = futures[future]
                try:
                    s, summary, error = future.result()
                    if error is not None:
                        failed.append(s)
                        seed_dir = out_dir / f"seed_{s}"
                        (seed_dir / "error.log").write_text(error, encoding="utf-8")
                        print(f"seed {s}: FAILED (see {seed_dir / 'error.log'})")
                    else:
                        summaries.append(summary)
                        print(
                            f"seed {s}: OK ("
                            f"val_f1={summary['best_val_f1']:.4f}, "
                            f"test_f1={summary['test_f1']:.4f}"
                            f")"
                        )
                except Exception:
                    failed.append(seed)
                    print(f"seed {seed}: FAILED (future error: {future.exception()})")

    # --- sequential mode ---
    else:
        summaries, failed = [], []
        for i, seed in enumerate(seeds, 1):
            print(f"\n{'='*60}")
            print(f"seed {i}/{n_seeds} ({seed}) starting...")
            print(f"{'='*60}")
            resolved_cfg = _resolve_config(config, seed)
            seed_dir = ensure_dir(out_dir / f"seed_{seed}")
            with (seed_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
                yaml.safe_dump(resolved_cfg, f, sort_keys=False, allow_unicode=False)
            try:
                summary = train_single_seed(
                    seed=seed,
                    output_dir=out_dir,
                    max_epochs=resolved_cfg["train"]["max_epochs"],
                    patience=resolved_cfg["train"]["patience"],
                    min_delta=resolved_cfg["train"]["min_delta"],
                    batch_size=resolved_cfg["train"]["batch_size"],
                    num_workers=resolved_cfg["runtime"]["num_workers"],
                    device=resolved_cfg["runtime"]["device"],
                    data_dir=resolved_cfg["data"]["data_dir"],
                    grad_clip_norm=resolved_cfg["train"]["grad_clip_norm"],
                    early_loss=resolved_cfg["train"]["early_loss"],
                    step_loss=resolved_cfg["train"]["step_loss"],
                    consistency_loss=resolved_cfg["train"]["consistency_loss"],
                    negative_early_penalty=resolved_cfg["train"][
                        "negative_early_penalty"
                    ],
                    early_ranking_loss=resolved_cfg["train"]["early_ranking_loss"],
                    sequence_augmentation=resolved_cfg["train"][
                        "sequence_augmentation"
                    ],
                    sampler_config=resolved_cfg["train"]["sampler"],
                    batch_sampler_config=resolved_cfg["train"]["batch_sampler"],
                    selection_metric=resolved_cfg["train"]["selection_metric"],
                    lr=resolved_cfg["train"]["lr"],
                    weight_decay=resolved_cfg["train"]["weight_decay"],
                    pin_memory=resolved_cfg["runtime"]["pin_memory"],
                    amp_enabled=resolved_cfg["runtime"]["amp_enabled"],
                    tf32_enabled=resolved_cfg["runtime"]["tf32_enabled"],
                    cudnn_benchmark=resolved_cfg["runtime"]["cudnn_benchmark"],
                    early_eval_enabled=resolved_cfg["runtime"]["early_eval_enabled"],
                    early_policy=resolved_cfg["runtime"]["early_policy"],
                    model_config=resolved_cfg["model"],
                )
                summaries.append(summary)
                print(f"seed {seed}: OK (val_f1={summary['best_val_f1']:.4f}, test_f1={summary['test_f1']:.4f})")
            except Exception:
                error_log = seed_dir / "error.log"
                error_log.write_text(traceback.format_exc(), encoding="utf-8")
                failed.append(seed)
                print(f"seed {seed}: FAILED (see {error_log})")

    agg = aggregate_seed_summaries(summaries, failed)
    write_json(out_dir / "aggregate_summary.json", agg)
    print(
        f"\n{'='*60}\n"
        f"all seeds done | success={agg['num_success']}/{n_seeds} failed={agg['num_failed']}\n"
        f"f1_mean={agg['f1_mean']:.4f} ± {agg['f1_std']:.4f}  "
        f"test_f1_mean={agg['test_f1_mean']:.4f} ± {agg['test_f1_std']:.4f}"
        + (
            f"  test_f1_latency_mean={agg['test_f1_latency_mean']:.4f}"
            if agg.get("test_f1_latency_mean") is not None
            else ""
        )
        + f"\n{'='*60}"
    )
    min_success = config["train"].get("min_success_seeds", 1)
    if agg["num_success"] < min_success:
        raise RuntimeError(
            f"Not enough successful seeds: {agg['num_success']} < {min_success}"
        )
    return agg
