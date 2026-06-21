"""用户级抑郁症数据集"""
import numpy as np
from torch.utils.data import Dataset as TorchDataset

from .loader import get_features, get_labels
from .preprocess import compute_stats, preprocess_user_videos


class DepressionDataset(TorchDataset):
    """
    用户级抑郁症检测数据集
    
    返回: (num_videos, 60, 161), label
    """
    def __init__(
        self,
        data_dir: str = "dataset/",
        split: str = "train",
        target_len: int = 60,
        stats: dict = None,
        preprocessed: bool = False,
    ):
        self.split = split
        self.target_len = target_len
        
        features, labels = get_features(data_dir)
        df = get_labels(data_dir + "labels.csv")
        
        split_df = df[df['split'] == split]
        
        self.features = features
        self.labels = labels
        self.user_names = split_df['names'].tolist()
        self.labels_arr = np.array([self.labels[name] for name in self.user_names])
        
        self.stats = stats
        self.preprocessed = preprocessed
        if preprocessed:
            self._preprocess_all()
    
    def _preprocess_all(self):
        """预处理所有用户数据"""
        self.user_features = []
        for name in self.user_names:
            videos = self.features[name]
            processed = preprocess_user_videos(videos, self.target_len, self.stats)
            self.user_features.append(processed)
    
    def __len__(self):
        return len(self.user_names)
    
    def __getitem__(self, idx):
        name = self.user_names[idx]
        
        if self.preprocessed:
            videos = self.user_features[idx]
        else:
            videos = preprocess_user_videos(self.features[name], self.target_len, self.stats)
        
        videos = np.array(videos, dtype=np.float32)
        label = self.labels_arr[idx]
        
        return videos, label
    
    def get_stats(self):
        """数据集统计"""
        video_counts = [len(self.features[name]) for name in self.user_names]
        return {
            'num_users': len(self.user_names),
            'num_depressed': int((self.labels_arr == 1).sum()),
            'num_non_depressed': int((self.labels_arr == 0).sum()),
            'avg_videos_per_user': np.mean(video_counts),
            'min_videos': int(np.min(video_counts)),
            'max_videos': int(np.max(video_counts)),
        }


def create_dataloaders(data_dir: str = "dataset/", target_len: int = 60, cache_dir: str = "dataset/"):
    """
    创建训练/验证/测试数据集，自动计算归一化统计量
    """
    features, _ = get_features(data_dir)
    df = get_labels(data_dir + "labels.csv")
    
    train_names = df[df['split'] == 'train']['names'].tolist()
    train_features = {name: features[name] for name in train_names}
    
    cache_path = f"{cache_dir}/stats_{target_len}.npz"
    stats = compute_stats(train_features, target_len, cache_path)
    
    print("\n创建数据集...")
    train_ds = DepressionDataset(data_dir, 'train', target_len, stats, preprocessed=True)
    val_ds = DepressionDataset(data_dir, 'val', target_len, stats, preprocessed=True)
    test_ds = DepressionDataset(data_dir, 'test', target_len, stats, preprocessed=True)
    
    return train_ds, val_ds, test_ds, stats


if __name__ == "__main__":
    train_ds, val_ds, test_ds, stats = create_dataloaders()
    
    print("\n=== 归一化统计量 ===")
    print(f"mean: {stats['mean'][:5]}...")
    print(f"std: {stats['std'][:5]}...")
    
    videos, label = train_ds[0]
    print(f"\n=== train sample ===")
    print(f"videos shape: {videos.shape}")
    print(f"label: {label}")
    print(f"值范围: [{videos.min():.2f}, {videos.max():.2f}]")