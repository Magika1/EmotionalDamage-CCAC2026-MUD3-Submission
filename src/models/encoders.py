import math
import torch
import torch.nn as nn


class SparseMoEFeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if top_k < 1 or top_k > num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.router = nn.Linear(d_model, self.num_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, dim_feedforward),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim_feedforward, d_model),
                )
                for _ in range(self.num_experts)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, d_model = x.shape
        flat_x = x.reshape(batch_size * seq_len, d_model)
        flat_valid = None
        if valid_mask is not None:
            flat_valid = valid_mask.reshape(batch_size * seq_len)

        router_logits = self.router(flat_x)
        router_probs = torch.softmax(router_logits, dim=-1)
        top_probs, top_indices = torch.topk(router_probs, k=self.top_k, dim=-1)
        top_weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        expert_outputs = torch.stack(
            [expert(flat_x) for expert in self.experts],
            dim=1,
        )
        gather_indices = top_indices.unsqueeze(-1).expand(-1, -1, d_model)
        selected_outputs = torch.gather(expert_outputs, dim=1, index=gather_indices)
        output = (selected_outputs * top_weights.unsqueeze(-1)).sum(dim=1)

        aux_loss = self._load_balancing_loss(router_probs, top_indices, flat_valid)
        return output.reshape(batch_size, seq_len, d_model), aux_loss

    def _load_balancing_loss(
        self,
        router_probs: torch.Tensor,
        top_indices: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if valid_mask is not None:
            valid_mask = valid_mask.to(dtype=torch.bool)
            if not bool(torch.any(valid_mask)):
                return router_probs.sum() * 0.0
            router_probs = router_probs[valid_mask]
            top_indices = top_indices[valid_mask]

        expert_mask = torch.nn.functional.one_hot(
            top_indices,
            num_classes=self.num_experts,
        ).to(dtype=router_probs.dtype)
        tokens_per_expert = expert_mask.sum(dim=1) / float(self.top_k)
        expert_fraction = tokens_per_expert.mean(dim=0)
        prob_fraction = router_probs.mean(dim=0)
        return self.num_experts * torch.sum(expert_fraction * prob_fraction)


class MoETransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.moe = SparseMoEFeedForward(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_output, _ = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout1(attn_output))
        valid_mask = None
        if src_key_padding_mask is not None:
            valid_mask = ~src_key_padding_mask
        moe_output, aux_loss = self.moe(x, valid_mask=valid_mask)
        x = self.norm2(x + self.dropout2(moe_output))
        return x, aux_loss


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2000, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        self._pe = self._build_pe(max_len, d_model)
        self.register_buffer('pe', self._pe)

    @staticmethod
    def _build_pe(length: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(length, d_model)
        position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            pe = self._build_pe(seq_len, self.d_model).to(x.device)
        else:
            pe = self.pe[:, :seq_len]
        x = x + pe
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        causal: bool = False,
        moe_enabled: bool = False,
        moe_num_experts: int = 4,
        moe_top_k: int = 2,
        moe_num_layers: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.causal = bool(causal)
        self.moe_enabled = bool(moe_enabled)
        self.moe_aux_loss: torch.Tensor | None = None
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        if self.moe_enabled:
            num_moe_layers = int(moe_num_layers)
            if num_moe_layers <= 0:
                num_moe_layers = num_layers
            if num_moe_layers > num_layers:
                raise ValueError("moe_num_layers must be <= num_layers")
            first_moe_layer = num_layers - num_moe_layers
            self.layers = nn.ModuleList(
                [
                    (
                        MoETransformerEncoderLayer(
                            d_model=d_model,
                            nhead=nhead,
                            dim_feedforward=dim_feedforward,
                            dropout=dropout,
                            num_experts=moe_num_experts,
                            top_k=moe_top_k,
                        )
                        if layer_idx >= first_moe_layer
                        else nn.TransformerEncoderLayer(
                            d_model=d_model,
                            nhead=nhead,
                            dim_feedforward=dim_feedforward,
                            dropout=dropout,
                            batch_first=True,
                        )
                    )
                    for layer_idx in range(num_layers)
                ]
            )
            self.transformer = None
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.layers = None

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        attn_mask = self._causal_mask(x.size(1), x.device) if self.causal else None
        src_key_padding_mask = None
        if mask is not None:
            src_key_padding_mask = ~mask
        self.moe_aux_loss = None
        if self.moe_enabled:
            aux_losses = []
            for layer in self.layers:
                if isinstance(layer, MoETransformerEncoderLayer):
                    x, aux_loss = layer(
                        x,
                        attn_mask=attn_mask,
                        src_key_padding_mask=src_key_padding_mask,
                    )
                    aux_losses.append(aux_loss)
                else:
                    x = layer(
                        x,
                        src_mask=attn_mask,
                        src_key_padding_mask=src_key_padding_mask,
                    )
            if aux_losses:
                self.moe_aux_loss = torch.stack(aux_losses).mean()
        else:
            x = self.transformer(
                x,
                mask=attn_mask,
                src_key_padding_mask=src_key_padding_mask,
            )
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).to(dtype=x.dtype)
            x = x * mask_expanded
        if return_sequence:
            return x
        if mask is not None:
            x = x.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)
        return x


class TransformerStatsEncoder(nn.Module):
    """Transformer sequence encoder followed by distribution summaries."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        causal: bool = False,
        metadata_dim: int = 0,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.metadata_dim = int(metadata_dim)
        self.sequence_encoder = TransformerEncoder(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            causal=causal,
        )
        self.output_proj = nn.Linear(d_model * 3 + self.metadata_dim, d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_sequence: bool = False,
        extra_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if return_sequence:
            raise ValueError("TransformerStatsEncoder does not support return_sequence=True")
        hidden = self.sequence_encoder(x, mask=mask, return_sequence=True)
        mean, std, max_values = StatsPoolingEncoder._masked_reduce(hidden, mask)
        pooled = torch.cat([mean, std, max_values], dim=-1)
        if self.metadata_dim > 0:
            if extra_features is None:
                extra_features = torch.zeros(
                    x.size(0),
                    self.metadata_dim,
                    dtype=x.dtype,
                    device=x.device,
                )
            if extra_features.size(-1) != self.metadata_dim:
                raise ValueError(
                    f"Expected extra_features dim {self.metadata_dim}, "
                    f"got {extra_features.size(-1)}"
                )
            pooled = torch.cat([pooled, extra_features.to(dtype=x.dtype)], dim=-1)
        return self.dropout(self.output_norm(self.output_proj(pooled)))


class StatsPoolingEncoder(nn.Module):
    """Encode a sequence with simple distribution summaries."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        dropout: float = 0.1,
        metadata_dim: int = 0,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.metadata_dim = int(metadata_dim)
        self.input_proj = nn.Linear(input_dim * 3 + self.metadata_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _masked_reduce(
        x: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            mean = x.mean(dim=1)
            std = x.std(dim=1, unbiased=False)
            max_values = x.max(dim=1).values
            return mean, std, max_values

        mask_expanded = mask.unsqueeze(-1).to(dtype=x.dtype)
        raw_lengths = mask_expanded.sum(dim=1)
        valid_rows = raw_lengths.squeeze(-1) > 0
        lengths = raw_lengths.clamp(min=1)
        masked_x = x * mask_expanded
        mean = masked_x.sum(dim=1) / lengths
        var = (((x - mean.unsqueeze(1)) * mask_expanded) ** 2).sum(dim=1) / lengths
        std = torch.sqrt(var.clamp(min=0.0) + 1e-6)
        max_values = x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min).max(dim=1).values
        mean = torch.where(valid_rows.unsqueeze(-1), mean, torch.zeros_like(mean))
        std = torch.where(valid_rows.unsqueeze(-1), std, torch.zeros_like(std))
        max_values = torch.where(valid_rows.unsqueeze(-1), max_values, torch.zeros_like(max_values))
        return mean, std, max_values

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_sequence: bool = False,
        extra_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if return_sequence:
            raise ValueError("StatsPoolingEncoder does not support return_sequence=True")
        mean, std, max_values = self._masked_reduce(x, mask)
        pooled = torch.cat([mean, std, max_values], dim=-1)
        if self.metadata_dim > 0:
            if extra_features is None:
                extra_features = torch.zeros(
                    x.size(0),
                    self.metadata_dim,
                    dtype=x.dtype,
                    device=x.device,
                )
            if extra_features.size(-1) != self.metadata_dim:
                raise ValueError(
                    f"Expected extra_features dim {self.metadata_dim}, "
                    f"got {extra_features.size(-1)}"
                )
            pooled = torch.cat([pooled, extra_features.to(dtype=x.dtype)], dim=-1)
        return self.dropout(self.norm(self.input_proj(pooled)))


class TemporalConvStatsEncoder(nn.Module):
    """Lightweight temporal convolution followed by stats pooling."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        dropout: float = 0.1,
        kernel_size: int = 3,
        num_layers: int = 1,
        metadata_dim: int = 0,
        **kwargs,
    ):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.d_model = d_model
        self.metadata_dim = int(metadata_dim)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Conv1d(
                        d_model,
                        d_model,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                    ),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(max(int(num_layers), 1))
            ]
        )
        self.output_proj = nn.Linear(d_model * 3 + self.metadata_dim, d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _apply_blocks(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        x = self.input_proj(x)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        for block in self.blocks:
            residual = x
            z = block[0](x).transpose(1, 2)
            z = block[1](z).transpose(1, 2)
            z = block[2](z)
            z = block[3](z)
            x = residual + z
            if mask is not None:
                x = x * mask.unsqueeze(-1).to(dtype=x.dtype)
        return x

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_sequence: bool = False,
        extra_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if return_sequence:
            raise ValueError("TemporalConvStatsEncoder does not support return_sequence=True")
        hidden = self._apply_blocks(x, mask)
        mean, std, max_values = StatsPoolingEncoder._masked_reduce(hidden, mask)
        pooled = torch.cat([mean, std, max_values], dim=-1)
        if self.metadata_dim > 0:
            if extra_features is None:
                extra_features = torch.zeros(
                    x.size(0),
                    self.metadata_dim,
                    dtype=x.dtype,
                    device=x.device,
                )
            if extra_features.size(-1) != self.metadata_dim:
                raise ValueError(
                    f"Expected extra_features dim {self.metadata_dim}, "
                    f"got {extra_features.size(-1)}"
                )
            pooled = torch.cat([pooled, extra_features.to(dtype=x.dtype)], dim=-1)
        return self.dropout(self.output_norm(self.output_proj(pooled)))


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int, dropout: float):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise ImportError(
                "MambaEncoder requires the optional dependency 'mamba-ssm'. "
                "Install it in the active conda environment before using "
                "user_encoder_type='mamba'."
            ) from exc
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mamba(self.norm(x)))


class MambaEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        num_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        causal: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.d_model = d_model
        self.input_proj = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_sequence: bool = False,
    ) -> torch.Tensor:
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).to(dtype=x.dtype)
            x = x * mask_expanded
        if return_sequence:
            return x
        if mask is not None:
            return x.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        return x.mean(dim=1)


def build_encoder(encoder_type: str, **kwargs) -> nn.Module:
    if encoder_type == "transformer":
        return TransformerEncoder(**kwargs)
    if encoder_type == "transformer_stats":
        return TransformerStatsEncoder(**kwargs)
    if encoder_type == "stats_pool":
        return StatsPoolingEncoder(**kwargs)
    if encoder_type == "conv_stats":
        return TemporalConvStatsEncoder(**kwargs)
    if encoder_type == "mamba":
        return MambaEncoder(**kwargs)
    raise ValueError(f"Unknown encoder type: {encoder_type}")
