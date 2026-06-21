import torch
import torch.nn as nn


class EarlyFusion(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _ModalFusionBase(nn.Module):
    def __init__(
        self,
        input_dim: int,
        visual_dim: int,
        audio_dim: int,
        hidden_dim: int,
    ):
        super().__init__()
        if visual_dim + audio_dim != input_dim:
            raise ValueError(
                "visual_dim + audio_dim must equal input_dim "
                f"({visual_dim} + {audio_dim} != {input_dim})"
            )
        self.input_dim = input_dim
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.hidden_dim = hidden_dim

    def _split_modalities(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x[..., : self.visual_dim], x[..., self.visual_dim :]


class LateFusion(_ModalFusionBase):
    def __init__(
        self,
        input_dim: int,
        visual_dim: int = 136,
        audio_dim: int = 25,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__(input_dim, visual_dim, audio_dim, hidden_dim)
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.output_proj = nn.Linear(hidden_dim * 2, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        visual, audio = self._split_modalities(x)
        fused = torch.cat([self.visual_proj(visual), self.audio_proj(audio)], dim=-1)
        return self.output_proj(fused)


class ResidualLateFusion(_ModalFusionBase):
    def __init__(
        self,
        input_dim: int,
        visual_dim: int = 136,
        audio_dim: int = 25,
        hidden_dim: int = 128,
        residual_alpha: float = 0.1,
        dropout: float = 0.0,
    ):
        super().__init__(input_dim, visual_dim, audio_dim, hidden_dim)
        self.residual_alpha = float(residual_alpha)
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.delta_proj = nn.Linear(hidden_dim * 2, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        visual, audio = self._split_modalities(x)
        delta = self.delta_proj(
            torch.cat([self.visual_proj(visual), self.audio_proj(audio)], dim=-1)
        )
        return x + self.residual_alpha * delta


class GatedFusion(_ModalFusionBase):
    def __init__(
        self,
        input_dim: int,
        visual_dim: int = 136,
        audio_dim: int = 25,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__(input_dim, visual_dim, audio_dim, hidden_dim)
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        visual, audio = self._split_modalities(x)
        visual_hidden = self.visual_proj(visual)
        audio_hidden = self.audio_proj(audio)
        gate = torch.sigmoid(self.gate(torch.cat([visual_hidden, audio_hidden], dim=-1)))
        fused = gate * visual_hidden + (1.0 - gate) * audio_hidden
        return self.output_proj(fused)


class AudioConditionedVisualFusion(_ModalFusionBase):
    def __init__(
        self,
        input_dim: int,
        visual_dim: int = 136,
        audio_dim: int = 25,
        hidden_dim: int = 32,
        alpha: float = 0.1,
        dropout: float = 0.0,
    ):
        super().__init__(input_dim, visual_dim, audio_dim, hidden_dim)
        self.alpha = float(alpha)
        self.audio_mlp = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.scale_proj = nn.Linear(hidden_dim, visual_dim)
        self.bias_proj = nn.Linear(hidden_dim, visual_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        visual, audio = self._split_modalities(x)
        if self.alpha == 0.0:
            return x
        audio_hidden = self.audio_mlp(audio)
        scale = torch.tanh(self.scale_proj(audio_hidden))
        bias = torch.tanh(self.bias_proj(audio_hidden))
        visual_mod = visual * (1.0 + self.alpha * scale) + self.alpha * bias
        return torch.cat([visual_mod, audio], dim=-1)
