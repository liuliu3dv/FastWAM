from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class RAEVideoAutoencoder(nn.Module):
    """Frame-wise wrapper that exposes the Wan VAE encode/decode interface."""

    def __init__(
        self,
        repo_path: str,
        encoder_cls: str = "Dinov2withNorm",
        encoder_config_path: str = "facebook/dinov2-with-registers-base",
        encoder_input_size: int = 224,
        encoder_params: dict[str, Any] | None = None,
        decoder_config_path: str = "vit_mae-base",
        decoder_patch_size: int = 16,
        pretrained_decoder_path: str | None = None,
        noise_tau: float = 0.0,
        reshape_to_2d: bool = True,
        normalization_stat_path: str | None = None,
        eps: float = 1e-5,
        compute_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.repo_path = str(Path(repo_path).expanduser())
        self.repo_root = Path(self.repo_path)
        repo_src = self.repo_root / "src"
        if not repo_src.is_dir():
            raise FileNotFoundError(f"RAE source directory not found: {repo_src}")
        if str(repo_src) not in sys.path:
            sys.path.insert(0, str(repo_src))

        from stage1.rae import RAE

        encoder_config_path = self._resolve_repo_path(encoder_config_path)
        decoder_config_path = self._resolve_repo_path(decoder_config_path)
        pretrained_decoder_path = self._resolve_repo_path(pretrained_decoder_path)
        normalization_stat_path = self._resolve_repo_path(normalization_stat_path)
        resolved_encoder_params = dict(encoder_params or {})
        for key in ("dinov2_path", "encoder_config_path", "pretrained_decoder_path", "normalization_stat_path"):
            if key in resolved_encoder_params:
                resolved_encoder_params[key] = self._resolve_repo_path(resolved_encoder_params[key])

        self.model = RAE(
            encoder_cls=encoder_cls,
            encoder_config_path=encoder_config_path,
            encoder_input_size=int(encoder_input_size),
            encoder_params=resolved_encoder_params,
            decoder_config_path=decoder_config_path,
            decoder_patch_size=int(decoder_patch_size),
            pretrained_decoder_path=pretrained_decoder_path,
            noise_tau=float(noise_tau),
            reshape_to_2d=bool(reshape_to_2d),
            normalization_stat_path=normalization_stat_path,
            eps=float(eps),
        ).eval().to(dtype=compute_dtype)
        self.compute_dtype = compute_dtype
        self.output_dtype = compute_dtype
        self.z_dim = int(self.model.latent_dim)
        # Keep compatibility with existing Wan VAE call sites that reach into `vae.model.z_dim`.
        self.model.z_dim = self.z_dim
        self.temporal_downsample_factor = 1
        self.upsampling_factor = int(getattr(self.model, "decoder_patch_size", self.model.encoder_patch_size))

    def to(self, *args, **kwargs):
        device, dtype, non_blocking, convert_to_format = torch._C._nn._parse_to(*args, **kwargs)
        if convert_to_format is not None:
            raise ValueError("`memory_format` is not supported for RAEVideoAutoencoder.to().")

        super().to(device=device, non_blocking=non_blocking)
        self.model.to(device=device, dtype=self.compute_dtype, non_blocking=non_blocking)
        if dtype is not None:
            self.output_dtype = dtype
        return self

    def _resolve_repo_path(self, value: str | None) -> str | None:
        if value is None:
            return None
        path = Path(value)

        def _candidates(raw: str) -> list[Path]:
            variants = [raw]
            replacements = [
                ("dinov2-with-registers-base", "dinov2-base"),
                ("dinov2_with_registers-base", "dinov2-base"),
                ("facebook_dinov2-with-registers-base", "facebook_dinov2-base"),
                ("facebook_dinov2_with_registers-base", "facebook_dinov2-base"),
            ]
            for src, dst in replacements:
                if src in raw:
                    variants.append(raw.replace(src, dst))
            return [Path(v) for v in dict.fromkeys(variants)]

        if path.is_absolute():
            for candidate in _candidates(str(path)):
                if candidate.exists():
                    return str(candidate)
            return str(path)

        for candidate_rel in _candidates(value):
            candidate = self.repo_root / candidate_rel
            if candidate.exists():
                return str(candidate)
        snapshot = self._resolve_hf_snapshot(value)
        if snapshot is not None:
            return snapshot
        return value

    @staticmethod
    def _resolve_hf_snapshot(repo_id: str) -> str | None:
        if "/" not in repo_id:
            return None
        hub_roots: list[Path] = []
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            hub_roots.append(Path(hf_home) / "hub")
        hub_roots.extend(
            [
                Path.home() / ".cache" / "huggingface" / "hub",
                Path("/tmp/hf_home/hub"),
            ]
        )
        model_dir_name = f"models--{repo_id.replace('/', '--')}"
        for hub_root in hub_roots:
            snapshots_dir = hub_root / model_dir_name / "snapshots"
            if not snapshots_dir.is_dir():
                continue
            snapshots = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
            if snapshots:
                return str(snapshots[-1])
        return None

    @staticmethod
    def _flatten_video(video: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        if video.ndim != 5:
            raise ValueError(f"`video` must be 5D [B, C, T, H, W], got {tuple(video.shape)}")
        b, c, t, h, w = video.shape
        frames = video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        return frames, b, t

    @staticmethod
    def _restore_video(frames: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
        _, c, h, w = frames.shape
        return frames.view(batch_size, num_frames, c, h, w).permute(0, 2, 1, 3, 4).contiguous()

    @staticmethod
    def _normalize_single_video_tensor(video: torch.Tensor) -> torch.Tensor:
        if video.ndim == 4:
            return video.unsqueeze(0)
        if video.ndim == 5:
            return video
        raise ValueError(f"`video` must be 4D [C,T,H,W] or 5D [B,C,T,H,W], got {tuple(video.shape)}")

    @staticmethod
    def _wan_to_rae_pixels(video: torch.Tensor) -> torch.Tensor:
        # Wan-side callers use [-1, 1], while original RAE expects image pixels in [0, 1].
        return ((video + 1.0) * 0.5).clamp(0.0, 1.0)

    @staticmethod
    def _rae_to_wan_pixels(video: torch.Tensor) -> torch.Tensor:
        # Convert RAE decoder outputs back to the Wan VAE contract.
        return (video * 2.0 - 1.0).clamp(-1.0, 1.0)

    @torch.no_grad()
    def encode(
        self,
        videos: torch.Tensor | list[torch.Tensor],
        device: str | torch.device,
        tiled: bool = False,
        tile_size=(34, 34),
        tile_stride=(18, 16),
    ) -> torch.Tensor | list[torch.Tensor]:
        del tiled, tile_size, tile_stride
        compute_dtype = self.compute_dtype
        output_dtype = self.output_dtype
        if isinstance(videos, list):
            outputs: list[torch.Tensor] = []
            for video in videos:
                video_5d = self._normalize_single_video_tensor(video).to(device=device, dtype=compute_dtype)
                video_5d = self._wan_to_rae_pixels(video_5d)
                frames, batch_size, num_frames = self._flatten_video(video_5d)
                latents = self.model.encode(frames)
                restored = self._restore_video(latents, batch_size, num_frames).to(
                    device=device,
                    dtype=output_dtype,
                )
                outputs.append(restored[0] if batch_size == 1 else restored)
            return outputs

        video = videos.to(device=device, dtype=compute_dtype)
        video = self._wan_to_rae_pixels(video)
        frames, batch_size, num_frames = self._flatten_video(video)
        latents = self.model.encode(frames)
        return self._restore_video(latents, batch_size, num_frames).to(device=device, dtype=output_dtype)

    @torch.no_grad()
    def decode(
        self,
        hidden_states: torch.Tensor,
        device: str | torch.device,
        tiled: bool = False,
        tile_size=(34, 34),
        tile_stride=(18, 16),
    ) -> torch.Tensor:
        del tiled, tile_size, tile_stride
        compute_dtype = self.compute_dtype
        output_dtype = self.output_dtype
        latents = hidden_states.to(device=device, dtype=compute_dtype)
        frames, batch_size, num_frames = self._flatten_video(latents)
        decoded = self.model.decode(frames)
        restored = self._restore_video(decoded, batch_size, num_frames)
        restored = self._rae_to_wan_pixels(restored)
        return restored.to(device=device, dtype=output_dtype)
