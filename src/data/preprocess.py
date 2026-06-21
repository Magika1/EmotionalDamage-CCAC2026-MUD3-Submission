"""预处理模块：去零帧、长度标准化、归一化"""
import numpy as np
from scipy import interpolate


def remove_zero_frames(video: np.ndarray, visual_dim: int = 136) -> np.ndarray:
    """移除零值无效帧（面部特征全零的帧）"""
    visual_feat = video[:, :visual_dim]
    valid_mask = np.any(visual_feat != 0, axis=1)
    return video[valid_mask]


def filter_short_videos(videos: list, min_frames: int = 5) -> list:
    """过滤短视频：清洗后 ≤ min_frames 的视频丢弃"""
    filtered = []
    for video in videos:
        if len(video) > min_frames:
            filtered.append(video)
    return filtered


def normalize_video_length(video: np.ndarray, target_len: int = 60) -> np.ndarray:
    """长度标准化：短序列插值扩展，长序列截断。"""
    orig_len = len(video)
    if orig_len == target_len:
        return video

    if orig_len > target_len:
        return video[:target_len]

    indices = np.linspace(0, orig_len - 1, target_len)
    left = np.floor(indices).astype(int)
    right = np.clip(left + 1, 0, orig_len - 1)
    frac = (indices - left).reshape(-1, 1)

    left_val = video[left]
    right_val = video[right]
    return ((1 - frac) * left_val + frac * right_val).astype(video.dtype)


def compute_stats(features_dict: dict, target_len: int = 60, cache_path: str = None, max_samples: int = 100000) -> dict:
    """
    计算归一化统计量（仅用训练集）
    通过采样限制计算量
    """
    if cache_path is None:
        cache_path = f"dataset/stats_{target_len}.npz"
    
    import os
    if os.path.exists(cache_path):
        print(f"加载缓存统计量: {cache_path}")
        data = np.load(cache_path)
        stats = {'mean': data['mean'], 'std': data['std']}
        return stats
    
    import random
    print("采样计算归一化统计量...")
    
    all_videos = [video for videos in features_dict.values() for video in videos]
    random.shuffle(all_videos)
    all_videos = all_videos[:max_samples]
    
    all_frames = []
    for video in all_videos:
        video = remove_zero_frames(video)
        if len(video) < 5:
            continue
        video = normalize_video_length(video, target_len)
        all_frames.append(video)
    
    all_frames = np.concatenate(all_frames, axis=0)
    
    stats = {
        'mean': np.mean(all_frames, axis=0),
        'std': np.std(all_frames, axis=0),
    }
    
    np.savez(cache_path, mean=stats['mean'], std=stats['std'])
    print(f"保存统计量到: {cache_path}")
    print(f"采样帧数: {len(all_frames)}, mean 范围: [{stats['mean'].min():.2f}, {stats['mean'].max():.2f}]")
    return stats


def normalize_video(video: np.ndarray, stats: dict) -> np.ndarray:
    """帧级归一化"""
    mean = stats['mean']
    std = stats['std']
    std = np.where(std == 0, 1, std)
    return (video - mean) / std


def preprocess_video(video: np.ndarray, target_len: int = 60, stats: dict = None) -> np.ndarray:
    """单视频预处理：去零帧 + 长度标准化 + 归一化"""
    video = remove_zero_frames(video)
    if len(video) <= 5:
        return np.array([])
    video = normalize_video_length(video, target_len)
    if stats is not None:
        video = normalize_video(video, stats)
    return video


def preprocess_user_videos(videos: list, target_len: int = 60, stats: dict = None) -> np.ndarray:
    """用户所有视频预处理，返回 (num_videos, target_len, 161)"""
    processed = []
    for video in videos:
        video = preprocess_video(video, target_len, stats)
        if video.size > 0:
            processed.append(video)
    return np.array(processed, dtype=np.float32)


if __name__ == "__main__":
    from loader import load_features
    
    features, _ = load_features()
    first_user = list(features.keys())[0]
    videos = features[first_user]
    
    print(f"用户 {first_user} 原始视频数: {len(videos)}")
    for i, v in enumerate(videos):
        print(f"  视频{i}: {v.shape}")
    
    processed = preprocess_user_videos(videos)
    print(f"预处理后视频数: {len(processed)}")
    for i, v in enumerate(processed):
        print(f"  视频{i}: {v.shape}")
