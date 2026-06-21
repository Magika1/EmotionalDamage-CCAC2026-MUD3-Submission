import numpy as np
import torch


def _normalize_sequence_augmentation(sequence_augmentation: dict | None) -> dict:
    if (
        not isinstance(sequence_augmentation, dict)
        or not sequence_augmentation.get("enabled", False)
    ):
        return {"enabled": False, "mode": "none"}
    return {
        "enabled": True,
        "mode": sequence_augmentation.get("mode"),
        "prefix_ratios": sequence_augmentation.get("prefix_ratios", [1.0]),
        "drop_prob": float(sequence_augmentation.get("drop_prob", 0.0)),
    }


def _random_prefix(videos: np.ndarray, prefix_ratios: list[float]) -> np.ndarray:
    ratio = float(np.random.choice(prefix_ratios))
    n = videos.shape[0]
    k = int(np.ceil(n * ratio))
    k = max(1, min(k, n))
    return videos[:k]


def _temporal_dropout(videos: np.ndarray, drop_prob: float) -> np.ndarray:
    n = videos.shape[0]
    if n <= 1 or drop_prob <= 0:
        return videos
    keep = np.random.random(n) >= drop_prob
    if not np.any(keep):
        keep[np.random.randint(0, n)] = True
    return videos[keep]


def _augment_videos(videos: np.ndarray, cfg: dict) -> np.ndarray:
    if not cfg["enabled"]:
        return videos
    mode = cfg["mode"]
    if mode == "random_prefix_sampling":
        return _random_prefix(videos, cfg["prefix_ratios"])
    if mode == "temporal_dropout":
        return _temporal_dropout(videos, cfg["drop_prob"])
    if mode == "feature_dropout":
        return videos
    raise ValueError(f"Unknown sequence augmentation mode: {mode}")


def collate_user_batch(batch):
    # 按视频数排序，减少 batch 内 padding 浪费
    batch = sorted(batch, key=lambda x: x[0].shape[0], reverse=True)
    videos_list, labels = zip(*batch)
    bsz = len(videos_list)
    max_videos = videos_list[0].shape[0]
    video_len = videos_list[0].shape[1]
    feat_dim = videos_list[0].shape[2]

    padded = torch.zeros((bsz, max_videos, video_len, feat_dim), dtype=torch.float32)
    mask = torch.zeros((bsz, max_videos), dtype=torch.bool)

    for i, videos in enumerate(videos_list):
        v = torch.from_numpy(np.asarray(videos, dtype=np.float32))
        n = v.shape[0]
        padded[i, :n] = v
        mask[i, :n] = True

    return padded, mask, torch.tensor(labels, dtype=torch.long)


def collate_user_batch_with_augmentation(batch, sequence_augmentation=None):
    cfg = _normalize_sequence_augmentation(sequence_augmentation)
    augmented = []
    for videos, label in batch:
        arr = np.asarray(videos, dtype=np.float32)
        augmented.append((_augment_videos(arr, cfg), label))

    padded, mask, labels = collate_user_batch(augmented)
    if cfg["enabled"] and cfg["mode"] == "feature_dropout" and cfg["drop_prob"] > 0:
        keep = torch.rand_like(padded) >= cfg["drop_prob"]
        padded = padded * keep.to(dtype=padded.dtype)
        padded = padded * mask[:, :, None, None].to(dtype=padded.dtype)
    return padded, mask, labels
