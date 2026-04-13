from __future__ import annotations

from types import SimpleNamespace

import torch


class DebugSmokeDataset(torch.utils.data.Dataset):
    """Small random dataset for end-to-end training smoke tests."""

    def __init__(
        self,
        length: int = 2,
        num_frames: int = 2,
        height: int = 224,
        width: int = 224,
        action_output_dim: int = 7,
        proprio_output_dim: int = 8,
        context_len: int = 4,
        text_dim: int = 4096,
        processor=None,
        **_: object,
    ):
        self.length = int(length)
        self.num_frames = int(num_frames)
        self.height = int(height)
        self.width = int(width)
        self.action_output_dim = int(action_output_dim)
        self.proprio_output_dim = int(proprio_output_dim)
        self.context_len = int(context_len)
        self.text_dim = int(text_dim)
        if processor is None:
            action_dim = self.action_output_dim
            proprio_dim = self.proprio_output_dim
        elif isinstance(processor, dict):
            action_dim = int(processor.get("action_output_dim", self.action_output_dim))
            proprio_dim = int(processor.get("proprio_output_dim", self.proprio_output_dim))
        else:
            action_dim = int(getattr(processor, "action_output_dim", self.action_output_dim))
            proprio_dim = int(getattr(processor, "proprio_output_dim", self.proprio_output_dim))
        self.processor = SimpleNamespace(
            action_output_dim=action_dim,
            proprio_output_dim=proprio_dim,
        )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        del idx
        action_horizon = max(self.num_frames - 1, 1)
        return {
            "video": torch.randn(3, self.num_frames, self.height, self.width),
            "action": torch.randn(action_horizon, self.action_output_dim),
            "proprio": torch.randn(1, self.proprio_output_dim),
            "context": torch.randn(self.context_len, self.text_dim),
            "context_mask": torch.ones(self.context_len, dtype=torch.bool),
            "image_is_pad": torch.zeros(self.num_frames, dtype=torch.bool),
            "action_is_pad": torch.zeros(action_horizon, dtype=torch.bool),
            "prompt": "",
        }
