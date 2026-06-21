"""Generate official round submission CSV from existing checkpoints."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.model import build_model
from src.utils.config import ModelConfig


HEADER = ["user_id", "pred_1", "pred_2", "pred_3", "pred_4", "pred_5"]
SAFE_FILENAME = re.compile(r"^[A-Za-z0-9_.-]+\.csv$")
ROUND_RE = re.compile(r"round_(\d+)$")
VISUAL_DIM = 136
AUDIO_DIM = 25
FEATURE_DIM = VISUAL_DIM + AUDIO_DIM
TARGET_LEN = 60

MODEL_MEMBERS = [
    {
        "id": "primary_early_s42",
        "group": "primary",
        "config": ROOT / "configs/primary_early.yaml",
        "ckpt": ROOT / "checkpoints/primary_early_seed42.pt",
    },
    {
        "id": "primary_early_s123",
        "group": "primary",
        "config": ROOT / "configs/primary_early.yaml",
        "ckpt": ROOT / "checkpoints/primary_early_seed123.pt",
    },
    {
        "id": "primary_early_s456",
        "group": "primary",
        "config": ROOT / "configs/primary_early.yaml",
        "ckpt": ROOT / "checkpoints/primary_early_seed456.pt",
    },
    {
        "id": "fusion_variant_s42",
        "group": "fusion",
        "config": ROOT / "configs/fusion_variant.yaml",
        "ckpt": ROOT / "checkpoints/fusion_variant_seed42.pt",
    },
    {
        "id": "fusion_variant_s123",
        "group": "fusion",
        "config": ROOT / "configs/fusion_variant.yaml",
        "ckpt": ROOT / "checkpoints/fusion_variant_seed123.pt",
    },
    {
        "id": "fusion_variant_s456",
        "group": "fusion",
        "config": ROOT / "configs/fusion_variant.yaml",
        "ckpt": ROOT / "checkpoints/fusion_variant_seed456.pt",
    },
    {
        "id": "stable_reference_s42",
        "group": "stable",
        "config": ROOT / "configs/stable_reference.yaml",
        "ckpt": ROOT / "checkpoints/stable_reference_seed42.pt",
    },
    {
        "id": "stable_reference_s123",
        "group": "stable",
        "config": ROOT / "configs/stable_reference.yaml",
        "ckpt": ROOT / "checkpoints/stable_reference_seed123.pt",
    },
    {
        "id": "stable_reference_s456",
        "group": "stable",
        "config": ROOT / "configs/stable_reference.yaml",
        "ckpt": ROOT / "checkpoints/stable_reference_seed456.pt",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate CCAC round submission CSV")
    parser.add_argument("--round-dir", required=True, help="Current round directory, e.g. submit/round_01")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--stats", default="artifacts/stats_60.npz", help="Normalization stats npz")
    parser.add_argument("--device", default="cuda", help="Inference device, default: cuda")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate an existing output CSV against the round manifest",
    )
    return parser.parse_args()


def parse_round_id(round_dir: Path) -> int:
    match = ROUND_RE.search(round_dir.name)
    if not match:
        raise ValueError(f"Cannot parse round id from directory name: {round_dir}")
    return int(match.group(1))


def validate_output_filename(output: Path) -> None:
    if not SAFE_FILENAME.fullmatch(output.name):
        raise ValueError(
            "Output filename must end with .csv and contain only letters, digits, "
            "underscore, dot, and hyphen"
        )


def load_manifest(round_dir: Path) -> tuple[list[str], set[str]]:
    counts_path = round_dir / "manifest/user_counts.csv"
    missing_path = round_dir / "manifest/missing_this_round.csv"
    if not counts_path.exists():
        raise FileNotFoundError(f"Missing manifest file: {counts_path}")
    if not missing_path.exists():
        raise FileNotFoundError(f"Missing manifest file: {missing_path}")

    counts = pd.read_csv(counts_path)
    missing = pd.read_csv(missing_path)
    if "public_user_id" not in counts.columns:
        raise ValueError(f"{counts_path} must contain public_user_id")
    if "public_user_id" not in missing.columns:
        raise ValueError(f"{missing_path} must contain public_user_id")
    user_ids = counts["public_user_id"].astype(str).tolist()
    missing_users = set(missing["public_user_id"].astype(str).tolist())
    return user_ids, missing_users


def discover_cumulative_rounds(round_dir: Path) -> list[Path]:
    current_round = parse_round_id(round_dir)
    parent = round_dir.parent
    rounds: list[tuple[int, Path]] = []
    for candidate in parent.iterdir():
        if not candidate.is_dir():
            continue
        match = ROUND_RE.search(candidate.name)
        if not match:
            continue
        round_id = int(match.group(1))
        if round_id <= current_round:
            rounds.append((round_id, candidate))
    rounds.sort(key=lambda item: item[0])
    if not rounds or rounds[-1][1] != round_dir:
        raise ValueError(f"Current round directory was not found in cumulative scan: {round_dir}")
    return [path for _, path in rounds]


def load_stats(stats_path: Path) -> dict[str, np.ndarray]:
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing normalization stats: {stats_path}")
    data = np.load(stats_path)
    mean = np.asarray(data["mean"], dtype=np.float32)
    std = np.asarray(data["std"], dtype=np.float32)
    if mean.shape[-1] != FEATURE_DIM or std.shape[-1] != FEATURE_DIM:
        raise ValueError(f"Stats must have feature dimension {FEATURE_DIM}: {stats_path}")
    return {"mean": mean, "std": np.where(std == 0, 1, std).astype(np.float32)}


def normalize_video_length(video: np.ndarray, target_len: int = TARGET_LEN) -> np.ndarray:
    orig_len = int(video.shape[0])
    if orig_len <= 0:
        return np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    if orig_len == target_len:
        return video.astype(np.float32, copy=False)
    if orig_len > target_len:
        return video[:target_len].astype(np.float32, copy=False)

    indices = np.linspace(0, orig_len - 1, target_len)
    left = np.floor(indices).astype(int)
    right = np.clip(left + 1, 0, orig_len - 1)
    frac = (indices - left).reshape(-1, 1)
    return ((1 - frac) * video[left] + frac * video[right]).astype(np.float32)


def preprocess_segment(
    visual: np.ndarray,
    audio: np.ndarray,
    stats: dict[str, np.ndarray],
    user_id: str,
    round_name: str,
    warnings: list[str],
    short_segments: set[str],
) -> np.ndarray:
    if visual.ndim != 2 or audio.ndim != 2:
        warnings.append(f"{user_id}/{round_name}: expected 2D arrays, got {visual.shape} and {audio.shape}")
        return np.zeros((TARGET_LEN, FEATURE_DIM), dtype=np.float32)
    if visual.shape[1] != VISUAL_DIM or audio.shape[1] != AUDIO_DIM:
        warnings.append(f"{user_id}/{round_name}: unexpected dims {visual.shape} and {audio.shape}")
        return np.zeros((TARGET_LEN, FEATURE_DIM), dtype=np.float32)
    if visual.shape[0] != audio.shape[0]:
        n = min(visual.shape[0], audio.shape[0])
        warnings.append(f"{user_id}/{round_name}: frame mismatch, truncating to {n}")
        visual = visual[:n]
        audio = audio[:n]

    raw_len = int(visual.shape[0])
    if raw_len <= 5:
        short_segments.add(user_id)

    if raw_len <= 0:
        warnings.append(f"{user_id}/{round_name}: empty raw segment, using zeros")
        video = np.zeros((TARGET_LEN, FEATURE_DIM), dtype=np.float32)
    else:
        visual = np.asarray(visual, dtype=np.float32)
        audio = np.asarray(audio, dtype=np.float32)
        combined = np.concatenate([visual, audio], axis=1)
        valid_mask = np.any(visual != 0, axis=1)
        cleaned = combined[valid_mask]
        if cleaned.shape[0] == 0:
            warnings.append(f"{user_id}/{round_name}: zero-frame cleaning removed all frames, using raw")
            cleaned = combined
        video = normalize_video_length(cleaned, TARGET_LEN)

    return ((video - stats["mean"]) / stats["std"]).astype(np.float32)


def load_user_sequences(
    user_ids: list[str],
    missing_users: set[str],
    cumulative_rounds: list[Path],
    stats: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], set[str], list[str]]:
    sequences: dict[str, np.ndarray] = {}
    short_segments: set[str] = set()
    warnings: list[str] = []

    for user_id in user_ids:
        if user_id in missing_users:
            continue
        segments = []
        for round_path in cumulative_rounds:
            round_id = parse_round_id(round_path)
            audio_path = round_path / "audios" / user_id / f"audio_round_{round_id:02d}.npy"
            visual_path = round_path / "visuals" / user_id / f"visual_round_{round_id:02d}.npy"
            if not audio_path.exists() or not visual_path.exists():
                continue
            audio = np.load(audio_path)
            visual = np.load(visual_path)
            segments.append(
                preprocess_segment(
                    visual=visual,
                    audio=audio,
                    stats=stats,
                    user_id=user_id,
                    round_name=round_path.name,
                    warnings=warnings,
                    short_segments=short_segments,
                )
            )
        if not segments:
            warnings.append(f"{user_id}: no usable cumulative segments, using one zero segment")
            segments = [np.zeros((TARGET_LEN, FEATURE_DIM), dtype=np.float32)]
        sequences[user_id] = np.stack(segments, axis=0).astype(np.float32)

    return sequences, short_segments, warnings


def load_model(member: dict[str, Path | str], device: str) -> torch.nn.Module:
    config_path = Path(member["config"])
    ckpt_path = Path(member["ckpt"])
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config for {member['id']}: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for {member['id']}: {ckpt_path}")

    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    valid_keys = {field.name for field in fields(ModelConfig)}
    model_cfg = {key: value for key, value in model_cfg.items() if key in valid_keys}
    model = build_model(ModelConfig(**model_cfg)).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def iter_batches(user_ids: list[str], sequences: dict[str, np.ndarray], batch_size: int):
    for start in range(0, len(user_ids), batch_size):
        batch_ids = user_ids[start : start + batch_size]
        max_videos = max(int(sequences[uid].shape[0]) for uid in batch_ids)
        videos = torch.zeros((len(batch_ids), max_videos, TARGET_LEN, FEATURE_DIM), dtype=torch.float32)
        mask = torch.zeros((len(batch_ids), max_videos), dtype=torch.bool)
        for i, uid in enumerate(batch_ids):
            arr = torch.from_numpy(sequences[uid])
            n = int(arr.shape[0])
            videos[i, :n] = arr
            mask[i, :n] = True
        yield batch_ids, videos, mask


def infer_member_probs(
    member: dict[str, Path | str],
    user_ids: list[str],
    sequences: dict[str, np.ndarray],
    device: str,
    batch_size: int,
) -> dict[str, float]:
    model = load_model(member, device)
    probs: dict[str, float] = {}
    use_cuda_amp = device.startswith("cuda") and torch.cuda.is_available()
    with torch.inference_mode():
        for batch_ids, videos, mask in iter_batches(user_ids, sequences, batch_size):
            videos = videos.to(device)
            mask = mask.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda_amp):
                logits = model(videos, mask)
            if isinstance(logits, dict):
                logits = logits["final_logits"]
            batch_probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()
            for uid, prob in zip(batch_ids, batch_probs):
                probs[uid] = float(prob)
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return probs


def make_predictions(
    user_ids: list[str],
    missing_users: set[str],
    sequences: dict[str, np.ndarray],
    device: str,
    batch_size: int,
) -> dict[str, list[int]]:
    active_user_ids = [uid for uid in user_ids if uid not in missing_users]
    member_probs: dict[str, dict[str, float]] = {}
    for member in MODEL_MEMBERS:
        print(f"Running inference: {member['id']}")
        member_probs[str(member["id"])] = infer_member_probs(
            member=member,
            user_ids=active_user_ids,
            sequences=sequences,
            device=device,
            batch_size=batch_size,
        )

    primary_ids = [str(m["id"]) for m in MODEL_MEMBERS if m["group"] == "primary"]
    fusion_ids = [str(m["id"]) for m in MODEL_MEMBERS if m["group"] == "fusion"]
    stable_ids = [str(m["id"]) for m in MODEL_MEMBERS if m["group"] == "stable"]

    def avg_prob(uid: str, ids: list[str]) -> float:
        return float(np.mean([member_probs[mid][uid] for mid in ids]))

    predictions: dict[str, list[int]] = {}
    for uid in user_ids:
        if uid in missing_users:
            predictions[uid] = [-1, -1, -1, -1, -1]
            continue

        primary_avg = avg_prob(uid, primary_ids)
        primary_fusion_avg = avg_prob(uid, primary_ids + fusion_ids)
        primary_stable_avg = avg_prob(uid, primary_ids + stable_ids)
        predictions[uid] = [
            int(primary_avg >= 0.5),
            int(primary_avg >= 0.55),
            int(primary_avg >= 0.6),
            int(primary_fusion_avg >= 0.55),
            int(primary_stable_avg >= 0.6),
        ]
    return predictions


def write_submission(output: Path, user_ids: list[str], predictions: dict[str, list[int]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for uid in user_ids:
            writer.writerow([uid] + predictions[uid])


def validate_submission(output: Path, round_dir: Path) -> dict[str, int]:
    validate_output_filename(output)
    user_ids, missing_users = load_manifest(round_dir)
    expected_users = set(user_ids)

    with output.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        raise ValueError("Submission CSV is empty")
    if rows[0] != HEADER:
        raise ValueError(f"Invalid header: {rows[0]}")
    if len(rows) != len(user_ids) + 1:
        raise ValueError(f"Invalid row count: got {len(rows)}, expected {len(user_ids) + 1}")

    seen: set[str] = set()
    pred_one_counts = [0, 0, 0, 0, 0]
    for row in rows[1:]:
        if len(row) != 6:
            raise ValueError(f"Invalid column count for row: {row}")
        uid = row[0]
        if uid not in expected_users:
            raise ValueError(f"Unknown user_id: {uid}")
        if uid in seen:
            raise ValueError(f"Duplicated user_id: {uid}")
        seen.add(uid)

        values = row[1:]
        if any(value == "" or value.lower() in {"nan", "inf", "-inf", "none"} for value in values):
            raise ValueError(f"Invalid empty/special value for {uid}: {values}")
        try:
            ints = [int(value) for value in values]
        except ValueError as exc:
            raise ValueError(f"Non-integer prediction for {uid}: {values}") from exc

        if uid in missing_users:
            if ints != [-1, -1, -1, -1, -1]:
                raise ValueError(f"Missing-round user must be all -1: {uid} -> {ints}")
        else:
            if any(value not in {0, 1} for value in ints):
                raise ValueError(f"Non-missing user must be 0/1 only: {uid} -> {ints}")
            for i, value in enumerate(ints):
                pred_one_counts[i] += int(value == 1)

    missing_seen = expected_users - seen
    if missing_seen:
        raise ValueError(f"Missing user rows: {sorted(missing_seen)}")

    return {
        "num_users": len(user_ids),
        "num_missing": len(missing_users),
        **{f"pred_{i + 1}_ones": count for i, count in enumerate(pred_one_counts)},
    }


def ensure_device(device: str) -> str:
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        visible = torch.cuda.device_count()
        if visible < 1:
            raise RuntimeError("CUDA requested but no visible CUDA device was found")
        cuda_visible = __import__("os").environ.get("CUDA_VISIBLE_DEVICES")
        if not cuda_visible:
            print("WARNING: CUDA_VISIBLE_DEVICES is not set; please bind an idle GPU explicitly.")
    return device


def main() -> None:
    args = parse_args()
    round_dir = Path(args.round_dir).resolve()
    output = Path(args.output).resolve()
    stats_path = Path(args.stats).resolve()

    validate_output_filename(output)
    if args.validate_only:
        summary = validate_submission(output, round_dir)
        print(f"Validation OK: {output}")
        print(summary)
        return

    device = ensure_device(args.device)
    user_ids, missing_users = load_manifest(round_dir)
    cumulative_rounds = discover_cumulative_rounds(round_dir)
    stats = load_stats(stats_path)
    sequences, short_segments, warnings = load_user_sequences(
        user_ids=user_ids,
        missing_users=missing_users,
        cumulative_rounds=cumulative_rounds,
        stats=stats,
    )
    predictions = make_predictions(
        user_ids=user_ids,
        missing_users=missing_users,
        sequences=sequences,
        device=device,
        batch_size=args.batch_size,
    )
    write_submission(output, user_ids, predictions)
    summary = validate_submission(output, round_dir)

    print(f"Output: {output}")
    print(f"Rounds used: {', '.join(path.name for path in cumulative_rounds)}")
    print(f"Total users: {summary['num_users']}")
    print(f"Missing this round: {summary['num_missing']}")
    print(
        "Predicted positives: "
        + ", ".join(f"pred_{i}={summary[f'pred_{i}_ones']}" for i in range(1, 6))
    )
    print(f"Short-segment fallback users: {','.join(sorted(short_segments)) or '(none)'}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    print("Validation OK")


if __name__ == "__main__":
    main()
