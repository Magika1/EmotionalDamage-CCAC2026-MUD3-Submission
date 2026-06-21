from dataclasses import dataclass, field, fields
from typing import List


@dataclass
class ModelConfig:
    model_type: str = "transformer"  # "transformer" | "lstm_han" | "lstm_attn"
    input_dim: int = 161
    video_len: int = 60
    video_encoder_type: str = "transformer"
    video_d_model: int = 128
    video_nhead: int = 4
    video_num_layers: int = 2
    video_dim_ff: int = 256
    video_metadata_enabled: bool = False
    video_metadata_dim: int = 8
    video_conv_kernel: int = 3
    video_conv_layers: int = 1
    video_split_modalities: bool = False
    video_split_fusion_type: str = "concat"
    user_encoder_type: str = "transformer"
    user_d_model: int = 128
    user_nhead: int = 4
    user_num_layers: int = 2
    user_dim_ff: int = 256
    fusion_type: str = "early"
    visual_dim: int = 136
    audio_dim: int = 25
    fusion_hidden_dim: int = 128
    fusion_audio_hidden_dim: int = 32
    fusion_alpha: float = 0.1
    fusion_residual_alpha: float = 0.1
    hidden_dim: int = 64
    num_classes: int = 2
    dropout: float = 0.3
    sequence_output_enabled: bool = False
    user_causal_attention: bool = False
    user_final_readout: str = "mean_pool"
    sequence_final_readout: str = "last_step"
    sequence_separate_heads: bool = False
    user_d_state: int = 16
    user_d_conv: int = 4
    user_expand: int = 2
    user_moe_enabled: bool = False
    user_moe_num_experts: int = 4
    user_moe_top_k: int = 2
    user_moe_aux_loss_weight: float = 0.01
    user_moe_num_layers: int = 0
    lstm_user_mode: str = "sequential"  # "sequential" | "batched"

    @classmethod
    def from_yaml(cls, path: str) -> "ModelConfig":
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f)
        if data is None:
            return cls()
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class TrainConfig:
    lr: float = 1e-4
    batch_size: int = 8
    max_epochs: int = 30
    patience: int = 5
    min_delta: float = 1e-4
    grad_clip_norm: float = 1.0
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456])
    min_success_seeds: int = 2
    selection_metric: str = "val_f1"
    device: str = "cuda"
    num_workers: int = 4
    output_dir: str = "outputs/phase3"

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f)
        if data is None:
            return cls()
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
