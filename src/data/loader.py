"""数据加载模块"""
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd


def load_pkl(pkl_path: str) -> Dict[str, Any]:
    """加载单个 pkl 文件"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data


def load_features(data_dir: str = "dataset/", verbose: bool = True) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, int]]:
    """
    加载所有特征数据

    Returns:
        features_dict: {user_name: List[video_array]}, 每个 video_array shape: (t, 161)
        labels_dict: {user_name: label}
    """
    data_dir = Path(data_dir)

    dep_data = load_pkl(data_dir / "dep_feat.pkl")
    nondep_data = load_pkl(data_dir / "nondep_feat.pkl")

    features_dict = {}
    labels_dict = {}

    for name_list, features_list, label in [
        (dep_data['name'], dep_data['features'], 1),
        (nondep_data['name'], nondep_data['features'], 0),
    ]:
        for name, user_videos in zip(name_list, features_list):
            videos = []
            for video in user_videos:
                if isinstance(video, np.ndarray):
                    videos.append(video)
                elif isinstance(video, list) and len(video) > 0:
                    videos.append(np.array(video))
            features_dict[name] = videos
            labels_dict[name] = label

    if verbose:
        print(f"加载完成: {len(features_dict)} 用户")
        print(f"抑郁用户: {sum(1 for l in labels_dict.values() if l == 1)}")
        print(f"非抑郁用户: {sum(1 for l in labels_dict.values() if l == 0)}")

    return features_dict, labels_dict


def load_labels(csv_path: str = "dataset/labels.csv", verbose: bool = True) -> pd.DataFrame:
    """加载标签文件"""
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"标签文件: {len(df)} 条记录")
        print(f"划分分布: {df['split'].value_counts().to_dict()}")
    return df


_cached_features = None
_cached_labels_dict = None
_cached_labels_df = None


def get_features(data_dir: str = "dataset/") -> Tuple[Dict[str, List[np.ndarray]], Dict[str, int]]:
    """获取特征（全局缓存）"""
    global _cached_features, _cached_labels_dict
    if _cached_features is None:
        _cached_features, _cached_labels_dict = load_features(data_dir)
    return _cached_features, _cached_labels_dict


def get_labels(csv_path: str = "dataset/labels.csv") -> pd.DataFrame:
    """获取标签（全局缓存）"""
    global _cached_labels_df
    if _cached_labels_df is None:
        _cached_labels_df = load_labels(csv_path)
    return _cached_labels_df


if __name__ == "__main__":
    features, labels = load_features()
    df = load_labels()