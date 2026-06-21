import torch
import torch.nn as nn

from .base import BaseModel
from .encoders import build_encoder
from .fusion import (
    AudioConditionedVisualFusion,
    EarlyFusion,
    GatedFusion,
    LateFusion,
    ResidualLateFusion,
)
from ..utils.config import ModelConfig


class UserDepressionModel(BaseModel):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.fusion = self._build_fusion(config)

        metadata_compatible_encoders = {"stats_pool", "conv_stats", "transformer_stats"}
        if config.video_metadata_enabled and config.video_encoder_type not in metadata_compatible_encoders:
            raise ValueError(
                "video_metadata_enabled currently requires "
                "video_encoder_type='stats_pool' or 'conv_stats'"
            )
        if config.video_split_modalities and config.video_encoder_type not in metadata_compatible_encoders:
            raise ValueError(
                "video_split_modalities currently requires "
                "video_encoder_type='stats_pool' or 'conv_stats'"
            )
        needs_modality_split = (
            config.video_split_modalities
            or config.video_metadata_enabled
            or config.fusion_type != "early"
        )
        if needs_modality_split and config.visual_dim + config.audio_dim != config.input_dim:
            raise ValueError(
                "visual_dim + audio_dim must equal input_dim "
                f"({config.visual_dim} + {config.audio_dim} != {config.input_dim})"
            )

        self.video_split_modalities = bool(config.video_split_modalities)
        valid_split_fusions = {"concat", "gated"}
        if config.video_split_fusion_type not in valid_split_fusions:
            raise ValueError(
                f"Unknown video_split_fusion_type: {config.video_split_fusion_type}"
            )
        video_encoder_kwargs = {
            "input_dim": config.input_dim,
            "d_model": config.video_d_model,
            "nhead": config.video_nhead,
            "num_layers": config.video_num_layers,
            "dim_feedforward": config.video_dim_ff,
            "dropout": config.dropout,
        }
        if self.video_split_modalities:
            visual_d_model = config.video_d_model // 2
            audio_d_model = config.video_d_model - visual_d_model
            branch_kwargs = dict(video_encoder_kwargs)
            branch_kwargs.pop("input_dim")
            branch_kwargs.pop("d_model")
            branch_kwargs["metadata_dim"] = 4 if config.video_metadata_enabled else 0
            if config.video_encoder_type == "conv_stats":
                branch_kwargs["kernel_size"] = config.video_conv_kernel
                branch_kwargs["num_layers"] = config.video_conv_layers
            self.visual_video_encoder = build_encoder(
                config.video_encoder_type,
                input_dim=config.visual_dim,
                d_model=visual_d_model,
                **branch_kwargs,
            )
            self.audio_video_encoder = build_encoder(
                config.video_encoder_type,
                input_dim=config.audio_dim,
                d_model=audio_d_model,
                **branch_kwargs,
            )
            self.video_split_fusion_type = config.video_split_fusion_type
            if self.video_split_fusion_type == "gated":
                self.video_split_candidate = nn.Sequential(
                    nn.Linear(config.video_d_model, config.video_d_model),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.video_d_model, config.video_d_model),
                )
                self.video_split_gate = nn.Linear(config.video_d_model, config.video_d_model)
                self.video_split_norm = nn.LayerNorm(config.video_d_model)
            else:
                self.video_split_candidate = None
                self.video_split_gate = None
                self.video_split_norm = None
            self.video_encoder = None
        else:
            self.video_split_fusion_type = "concat"
            self.video_split_candidate = None
            self.video_split_gate = None
            self.video_split_norm = None
            if config.video_encoder_type in metadata_compatible_encoders:
                video_encoder_kwargs["metadata_dim"] = (
                    config.video_metadata_dim if config.video_metadata_enabled else 0
                )
            if config.video_encoder_type == "conv_stats":
                video_encoder_kwargs["kernel_size"] = config.video_conv_kernel
                video_encoder_kwargs["num_layers"] = config.video_conv_layers
            self.video_encoder = build_encoder(
                config.video_encoder_type,
                **video_encoder_kwargs,
            )

        user_encoder_kwargs = {
            "input_dim": config.video_d_model,
            "d_model": config.user_d_model,
            "nhead": config.user_nhead,
            "num_layers": config.user_num_layers,
            "dim_feedforward": config.user_dim_ff,
            "dropout": config.dropout,
            "causal": config.user_causal_attention,
        }
        if config.user_moe_enabled:
            if config.user_encoder_type != "transformer":
                raise ValueError("user_moe_enabled requires user_encoder_type='transformer'")
            user_encoder_kwargs.update(
                {
                    "moe_enabled": True,
                    "moe_num_experts": config.user_moe_num_experts,
                    "moe_top_k": config.user_moe_top_k,
                    "moe_num_layers": config.user_moe_num_layers,
                }
            )
        if config.user_encoder_type == "mamba":
            user_encoder_kwargs.update(
                {
                    "d_state": config.user_d_state,
                    "d_conv": config.user_d_conv,
                    "expand": config.user_expand,
                }
            )
        self.user_encoder = build_encoder(config.user_encoder_type, **user_encoder_kwargs)

        self.classifier = self._build_classifier(config)
        self.final_classifier = self.classifier
        self.step_classifier = self.classifier
        if config.sequence_separate_heads:
            self.final_classifier = self.classifier
            self.step_classifier = self._build_classifier(config)
        valid_user_readouts = {"mean_pool", "attention_pool"}
        if config.user_final_readout not in valid_user_readouts:
            raise ValueError(
                f"Unknown user_final_readout: {config.user_final_readout}"
            )
        valid_readouts = {"last_step", "mean_pool", "attention_pool"}
        if config.sequence_final_readout not in valid_readouts:
            raise ValueError(
                f"Unknown sequence_final_readout: {config.sequence_final_readout}"
            )
        self.user_final_attention = (
            nn.Linear(config.user_d_model, 1)
            if config.user_final_readout == "attention_pool"
            else None
        )
        self.sequence_attention = (
            nn.Linear(config.user_d_model, 1)
            if config.sequence_final_readout == "attention_pool"
            else None
        )

    def _build_fusion(self, config: ModelConfig) -> nn.Module:
        if config.fusion_type == "early":
            return EarlyFusion(config.input_dim)
        if config.fusion_type == "late":
            return LateFusion(
                input_dim=config.input_dim,
                visual_dim=config.visual_dim,
                audio_dim=config.audio_dim,
                hidden_dim=config.fusion_hidden_dim,
                dropout=config.dropout,
            )
        if config.fusion_type == "residual_late":
            return ResidualLateFusion(
                input_dim=config.input_dim,
                visual_dim=config.visual_dim,
                audio_dim=config.audio_dim,
                hidden_dim=config.fusion_hidden_dim,
                residual_alpha=config.fusion_residual_alpha,
                dropout=config.dropout,
            )
        if config.fusion_type == "gated":
            return GatedFusion(
                input_dim=config.input_dim,
                visual_dim=config.visual_dim,
                audio_dim=config.audio_dim,
                hidden_dim=config.fusion_hidden_dim,
                dropout=config.dropout,
            )
        if config.fusion_type == "audio_conditioned_visual":
            return AudioConditionedVisualFusion(
                input_dim=config.input_dim,
                visual_dim=config.visual_dim,
                audio_dim=config.audio_dim,
                hidden_dim=config.fusion_audio_hidden_dim,
                alpha=config.fusion_alpha,
                dropout=config.dropout,
            )
        raise ValueError(f"Unknown fusion type: {config.fusion_type}")

    def _build_classifier(self, config: ModelConfig) -> nn.Module:
        return nn.Sequential(
            nn.Linear(config.user_d_model, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    @staticmethod
    def _last_valid_indices(
        video_mask: torch.Tensor | None,
        batch_size: int,
        num_videos: int,
        device,
    ) -> torch.Tensor:
        if video_mask is None:
            return torch.full((batch_size,), num_videos - 1, dtype=torch.long, device=device)
        lengths = video_mask.sum(dim=1).to(dtype=torch.long)
        return torch.clamp(lengths - 1, min=0)

    @staticmethod
    def _validate_sequence_video_mask(video_mask: torch.Tensor | None) -> None:
        if video_mask is None:
            return
        if torch.any(video_mask.sum(dim=1) == 0):
            raise ValueError("sequence output requires at least one valid video per user")

    @staticmethod
    def _masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return hidden.mean(dim=1)
        weights = mask.unsqueeze(-1).to(dtype=hidden.dtype)
        return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)

    def _attention_pool(self, hidden: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        return self._masked_attention_pool(hidden, mask, self.sequence_attention)

    @staticmethod
    def _masked_attention_pool(
        hidden: torch.Tensor,
        mask: torch.Tensor | None,
        attention: nn.Linear | None,
    ) -> torch.Tensor:
        if attention is None:
            raise RuntimeError("attention_pool requires an attention layer")
        scores = attention(hidden).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1).to(dtype=hidden.dtype)
        return (hidden * weights).sum(dim=1)

    def _compute_video_metadata(self, videos_flat: torch.Tensor) -> torch.Tensor:
        visual = videos_flat[..., : self.config.visual_dim]
        audio = videos_flat[..., self.config.visual_dim :]
        visual_abs = visual.abs()
        audio_abs = audio.abs()
        visual_delta = torch.diff(visual, dim=1).abs()
        audio_delta = torch.diff(audio, dim=1).abs()
        features = torch.stack(
            [
                torch.log1p(visual_abs.mean(dim=(1, 2))),
                torch.log1p(visual.std(dim=(1, 2), unbiased=False).clamp(min=0.0)),
                torch.log1p(audio_abs.mean(dim=(1, 2))),
                torch.log1p(audio.std(dim=(1, 2), unbiased=False).clamp(min=0.0)),
                torch.log1p(visual_delta.mean(dim=(1, 2))),
                torch.log1p(visual_delta.std(dim=(1, 2), unbiased=False).clamp(min=0.0)),
                torch.log1p(audio_delta.mean(dim=(1, 2))),
                torch.log1p(audio_delta.std(dim=(1, 2), unbiased=False).clamp(min=0.0)),
            ],
            dim=1,
        )
        return features[:, : self.config.video_metadata_dim]

    @staticmethod
    def _split_video_metadata(
        video_metadata: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if video_metadata is None:
            return None, None
        if video_metadata.size(-1) < 8:
            raise ValueError("split modality metadata requires video_metadata_dim >= 8")
        visual_metadata = video_metadata[:, [0, 1, 4, 5]]
        audio_metadata = video_metadata[:, [2, 3, 6, 7]]
        return visual_metadata, audio_metadata

    def _fuse_split_video_reprs(
        self,
        visual_reprs: torch.Tensor,
        audio_reprs: torch.Tensor,
    ) -> torch.Tensor:
        fused = torch.cat([visual_reprs, audio_reprs], dim=-1)
        if self.video_split_fusion_type == "concat":
            return fused
        candidate = self.video_split_candidate(fused)
        gate = torch.sigmoid(self.video_split_gate(fused))
        return self.video_split_norm(gate * candidate + (1.0 - gate) * fused)

    def _sequence_final_logits(
        self,
        user_hidden: torch.Tensor,
        step_logits: torch.Tensor,
        video_mask: torch.Tensor | None,
        batch_size: int,
        num_videos: int,
        device,
    ) -> torch.Tensor:
        readout = self.config.sequence_final_readout
        if readout == "last_step":
            last_indices = self._last_valid_indices(video_mask, batch_size, num_videos, device)
            batch_indices = torch.arange(batch_size, device=device)
            if self.config.sequence_separate_heads:
                return self.final_classifier(user_hidden[batch_indices, last_indices])
            return step_logits[batch_indices, last_indices]
        if readout == "mean_pool":
            return self.final_classifier(self._masked_mean_pool(user_hidden, video_mask))
        if readout == "attention_pool":
            return self.final_classifier(self._attention_pool(user_hidden, video_mask))
        raise ValueError(f"Unknown sequence_final_readout: {readout}")

    def _attach_user_moe_aux_loss(
        self,
        output: torch.Tensor | dict[str, torch.Tensor],
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        aux_loss = getattr(self.user_encoder, "moe_aux_loss", None)
        if aux_loss is None or not self.config.user_moe_enabled:
            return output
        if isinstance(output, dict):
            result = dict(output)
        else:
            result = {"final_logits": output}
        result["moe_aux_loss"] = aux_loss
        result["moe_aux_loss_weight"] = torch.as_tensor(
            float(self.config.user_moe_aux_loss_weight),
            dtype=aux_loss.dtype,
            device=aux_loss.device,
        )
        return result

    def forward(
        self,
        videos: torch.Tensor,
        video_mask: torch.Tensor = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        batch_size, num_videos, video_len, feat_dim = videos.shape

        videos_flat = videos.reshape(batch_size * num_videos, video_len, feat_dim)
        video_metadata = (
            self._compute_video_metadata(videos_flat)
            if self.config.video_metadata_enabled
            else None
        )
        video_mask_flat = None
        if video_mask is not None:
            video_mask_flat = video_mask.reshape(batch_size * num_videos)
            video_mask_flat = video_mask_flat.unsqueeze(1).expand(-1, video_len)
            video_mask_flat = video_mask_flat.reshape(batch_size * num_videos, video_len)

        if self.video_split_modalities:
            visual = videos_flat[..., : self.config.visual_dim]
            audio = videos_flat[..., self.config.visual_dim :]
            visual_metadata, audio_metadata = self._split_video_metadata(video_metadata)
            if visual_metadata is None:
                visual_reprs = self.visual_video_encoder(visual, mask=video_mask_flat)
                audio_reprs = self.audio_video_encoder(audio, mask=video_mask_flat)
            else:
                visual_reprs = self.visual_video_encoder(
                    visual,
                    mask=video_mask_flat,
                    extra_features=visual_metadata,
                )
                audio_reprs = self.audio_video_encoder(
                    audio,
                    mask=video_mask_flat,
                    extra_features=audio_metadata,
                )
            video_reprs = self._fuse_split_video_reprs(visual_reprs, audio_reprs)
        else:
            videos_flat = self.fusion(videos_flat)
            if video_metadata is None:
                video_reprs = self.video_encoder(videos_flat, mask=video_mask_flat)
            else:
                video_reprs = self.video_encoder(
                    videos_flat,
                    mask=video_mask_flat,
                    extra_features=video_metadata,
                )
        video_reprs = video_reprs.reshape(batch_size, num_videos, self.config.video_d_model)

        if self.config.sequence_output_enabled:
            self._validate_sequence_video_mask(video_mask)
            user_hidden = self.user_encoder(video_reprs, mask=video_mask, return_sequence=True)
            step_logits = self.step_classifier(user_hidden)
            final_logits = self._sequence_final_logits(
                user_hidden,
                step_logits,
                video_mask,
                batch_size,
                num_videos,
                videos.device,
            )
            return self._attach_user_moe_aux_loss(
                {"final_logits": final_logits, "step_logits": step_logits}
            )

        if self.config.user_final_readout == "attention_pool":
            user_hidden = self.user_encoder(video_reprs, mask=video_mask, return_sequence=True)
            user_repr = self._masked_attention_pool(
                user_hidden,
                video_mask,
                self.user_final_attention,
            )
        else:
            user_repr = self.user_encoder(video_reprs, mask=video_mask)

        logits = self.classifier(user_repr)
        return self._attach_user_moe_aux_loss(logits)


def build_model(config: ModelConfig) -> "BaseModel":
    if config.model_type == "lstm_han":
        from .lstm_han import LSTMHanModel
        return LSTMHanModel(config)
    if config.model_type == "lstm_attn":
        from .lstm_han import LSTMAttnModel
        return LSTMAttnModel(config)
    return UserDepressionModel(config)
