from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    @abstractmethod
    def forward(self, videos: torch.Tensor, video_mask: torch.Tensor = None) -> torch.Tensor:
        raise NotImplementedError

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
