import torch
import torch.nn as nn

from .base import BaseModel
from ..utils.config import ModelConfig


class Attention(nn.Module):
    def __init__(self, express_size):
        super().__init__()
        self.express_size = express_size
        self.to_K = nn.Linear(express_size, express_size)
        self.query = nn.Linear(express_size, 1, bias=False)
        torch.nn.init.xavier_uniform_(self.to_K.weight)
        torch.nn.init.xavier_uniform_(self.query.weight)

    def forward(self, value, mask=None):
        texts_K = torch.tanh(self.to_K(value))
        scores = self.query(texts_K)

        if mask is not None:
            max_vals = torch.max(scores, dim=1, keepdim=True).values.detach()
            exps = torch.exp(scores.float() - max_vals.float()) * mask
            sum_exps = exps.sum(dim=1, keepdim=True)
            temp_scores = exps / (sum_exps + 1e-8)
        else:
            temp_scores = nn.functional.softmax(scores, dim=1, dtype=torch.float32)

        return torch.bmm(temp_scores.permute((0, 2, 1)), value).squeeze(dim=1)


class LSTMHanModel(BaseModel):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.user_d_model  # 256
        t_downsample = 4

        self.v_downsample = nn.Conv1d(
            config.input_dim, d, kernel_size=16, stride=t_downsample, padding=8
        )
        self.v_encoder = nn.LSTM(
            input_size=d,
            hidden_size=d // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.v_att = Attention(express_size=d)

        self.u_encoder = nn.LSTM(
            input_size=d,
            hidden_size=d // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.u_att = Attention(express_size=d)

        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(d, config.num_classes)
        self.step_classifier = nn.Linear(d, config.num_classes)

    def _forward_sequential(self, videos, video_mask):
        B, N, T, D = videos.shape

        # 将所有视频的帧拼接为一个长序列（与原始 CCAC baseline 完全一致）
        # (B, N, T, D) -> (B, D, N, T) -> (B, D, N*T)
        features = videos.permute(0, 3, 1, 2).contiguous().view(B, D, -1)

        v_feats = self.v_downsample(features).transpose(1, 2)  # (B, N*T', d)
        v_feats, _ = self.v_encoder(v_feats)  # (B, N*T', d)
        v_feats = self.v_att(v_feats)  # (B, d)

        # 逐用户循环（忠实原版）
        user_feats = []
        for i in range(B):
            single = v_feats[i]
            if single.dim() == 1:
                single = single.unsqueeze(0).unsqueeze(0)  # (1, 1, d)
            elif single.dim() == 2:
                single = single.unsqueeze(0)
            elif single.dim() != 3:
                raise ValueError(f"Unexpected single_feat shape: {single.shape}")
            z, _ = self.u_encoder(single)
            z = self.u_att(z)
            user_feats.append(z)

        z = torch.cat(user_feats, dim=0)  # (B, d)
        z = torch.relu(z)
        z = self.dropout(z)
        return self.classifier(z)

    def _forward_batched(self, videos, video_mask):
        B, N, T, D = videos.shape

        if video_mask is not None:
            user_lengths = video_mask.sum(dim=1).to(dtype=torch.long)
        else:
            user_lengths = torch.full((B,), N, dtype=torch.long, device=videos.device)

        # 逐视频独立处理
        # (B, N, T, D) -> (B*N, T, D) -> (B*N, D, T)
        videos_flat = videos.reshape(B * N, T, D).permute(0, 2, 1)  # (B*N, D, T)
        v_feats = self.v_downsample(videos_flat)  # (B*N, d, T')
        v_feats = v_feats.transpose(1, 2)  # (B*N, T', d)
        v_feats, _ = self.v_encoder(v_feats)  # (B*N, T', d)
        v_feats = self.v_att(v_feats)  # (B*N, d)
        v_feats = v_feats.reshape(B, N, self.config.user_d_model)  # (B, N, d)

        # 用户级 LSTM：pack_padded_sequence 批量处理
        lengths_cpu = user_lengths.cpu().tolist()
        packed = nn.utils.rnn.pack_padded_sequence(
            v_feats, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        u_out, _ = self.u_encoder(packed)
        u_out, _ = nn.utils.rnn.pad_packed_sequence(u_out, batch_first=True)  # (B, N, d)

        # 用户级 Attention（带 mask，裁剪到 pad_packed_sequence 后的实际长度）
        max_user_len = u_out.size(1)
        att_mask = None
        if video_mask is not None:
            att_mask = video_mask[:, :max_user_len].unsqueeze(-1).float()
        u_feats = self.u_att(u_out, mask=att_mask)  # (B, d)
        u_feats = torch.relu(u_feats)
        u_feats = self.dropout(u_feats)

        logits = self.classifier(u_feats)

        if self.config.sequence_output_enabled:
            step_logits = self.step_classifier(u_out)  # (B, N, num_classes)
            return {"final_logits": logits, "step_logits": step_logits}
        return logits

    def forward(self, videos: torch.Tensor, video_mask: torch.Tensor = None):
        if self.config.lstm_user_mode == "batched":
            return self._forward_batched(videos, video_mask)
        return self._forward_sequential(videos, video_mask)


class LSTMAttnModel(BaseModel):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.user_d_model
        t_downsample = 4

        self.v_downsample = nn.Conv1d(
            config.input_dim, d, kernel_size=16, stride=t_downsample, padding=8
        )
        self.v_encoder = nn.LSTM(
            input_size=d,
            hidden_size=d // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.v_att = Attention(express_size=d)
        self.classifier = nn.Linear(d, config.num_classes)

    def forward(self, videos: torch.Tensor, video_mask: torch.Tensor = None):
        B, N, T, D = videos.shape

        if video_mask is not None:
            user_lengths = video_mask.sum(dim=1).to(dtype=torch.long).tolist()
        else:
            user_lengths = [N] * B

        # 逐用户处理（与原版 LSTM_attn 一致）
        user_feats = []
        start = 0
        for length in user_lengths:
            u_videos = videos[start : start + 1, :length]  # (1, length, T, D)
            # permute + view: (1, length, T, D) -> (1, D, length*T)
            u_videos = u_videos.permute(0, 3, 1, 2).contiguous()
            u_videos = u_videos.view(1, u_videos.size(1), -1)  # (1, D, length*T)

            v_feats = self.v_downsample(u_videos).transpose(1, 2)  # (1, T', d)
            z, _ = self.v_encoder(v_feats)  # (1, T', d)
            z = self.v_att(z)  # (1, d)
            user_feats.append(z)
            start += 1

        z = torch.cat(user_feats, dim=0)  # (B, d)
        z = torch.relu(z)
        return self.classifier(z)
