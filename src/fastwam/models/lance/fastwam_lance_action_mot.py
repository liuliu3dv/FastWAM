from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from fastwam.models.wan22.wan_video_dit import sinusoidal_embedding_1d

from .fastwam_lance import TensorMaskList, _load_lance_from_codebase


class LanceActionMoTDenoiser(nn.Module):
    """Action branch mixed with context tokens by Lance's MoT decoder."""

    def __init__(
        self,
        language_model: nn.Module,
        action_dim: int,
        context_dim: int,
        hidden_size: int,
        freq_dim: int = 256,
        max_position_embeddings: int = 8192,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.language_model = language_model
        self.action_dim = int(action_dim)
        self.context_dim = int(context_dim)
        self.hidden_size = int(hidden_size)
        self.freq_dim = int(freq_dim)
        self.max_position_embeddings = int(max_position_embeddings)

        self.action_encoder = nn.Linear(self.action_dim, self.hidden_size)
        self.context_embedding = (
            nn.Identity()
            if self.context_dim == self.hidden_size
            else nn.Sequential(
                nn.Linear(self.context_dim, self.hidden_size),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.action_norm = nn.LayerNorm(self.hidden_size)
        self.action_head = nn.Linear(self.hidden_size, self.action_dim)
        self.dropout = nn.Dropout(float(dropout))

    @property
    def use_moe(self) -> bool:
        return bool(getattr(self.language_model, "model", self.language_model).use_moe)

    @staticmethod
    def _build_full_attention_masks(sample_lens: list[int], device: torch.device) -> TensorMaskList:
        return TensorMaskList(
            [torch.zeros((length, length), dtype=torch.float32, device=device) for length in sample_lens]
        )

    def _pack_inputs(
        self,
        *,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
    ) -> dict[str, Any]:
        if action_tokens.ndim != 3:
            raise ValueError(f"`action_tokens` must be [B,T,D], got {tuple(action_tokens.shape)}")
        if action_tokens.shape[-1] != self.action_dim:
            raise ValueError(f"`action_tokens` last dim must be {self.action_dim}, got {action_tokens.shape[-1]}")
        if context.ndim != 3:
            raise ValueError(f"`context` must be [B,L,D], got {tuple(context.shape)}")
        if context.shape[-1] not in (self.context_dim, self.hidden_size):
            raise ValueError(
                f"`context` last dim must be {self.context_dim} or {self.hidden_size}, got {context.shape[-1]}"
            )
        if context.shape[0] != action_tokens.shape[0]:
            raise ValueError("Batch mismatch between action tokens and context.")
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be [B] or [1], got {tuple(timestep.shape)}")

        batch_size, action_len, _ = action_tokens.shape
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(f"`timestep` length must be {batch_size}, got {timestep.shape[0]}")

        if context_mask is None:
            context_mask = torch.ones((batch_size, context.shape[1]), dtype=torch.bool, device=context.device)
        else:
            context_mask = context_mask.to(device=context.device, dtype=torch.bool)
            if context_mask.shape != context.shape[:2]:
                raise ValueError(
                    f"`context_mask` must match context [B,L], got {tuple(context_mask.shape)} vs {tuple(context.shape[:2])}"
                )

        context_emb = context if context.shape[-1] == self.hidden_size else self.context_embedding(context)
        action_emb = self.action_encoder(action_tokens)
        action_emb = action_emb + self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep)).unsqueeze(1)

        packed_chunks: list[torch.Tensor] = []
        sample_lens: list[int] = []
        und_indexes: list[torch.Tensor] = []
        action_indexes: list[torch.Tensor] = []
        offset = 0
        for batch_idx in range(batch_size):
            valid_context = context_emb[batch_idx][context_mask[batch_idx]]
            chunk = torch.cat([valid_context, action_emb[batch_idx]], dim=0)
            if chunk.shape[0] > self.max_position_embeddings:
                raise ValueError(
                    f"Packed Lance sequence length {chunk.shape[0]} exceeds max_position_embeddings="
                    f"{self.max_position_embeddings}."
                )
            packed_chunks.append(chunk)
            sample_lens.append(int(chunk.shape[0]))
            if valid_context.numel() > 0:
                und_indexes.append(torch.arange(offset, offset + valid_context.shape[0], device=chunk.device))
            action_indexes.append(
                torch.arange(
                    offset + valid_context.shape[0],
                    offset + valid_context.shape[0] + action_len,
                    device=chunk.device,
                )
            )
            offset += int(chunk.shape[0])

        packed_sequence = self.dropout(torch.cat(packed_chunks, dim=0))
        return {
            "packed_sequence": packed_sequence,
            "sample_lens": sample_lens,
            "packed_position_ids": torch.cat(
                [torch.arange(length, device=packed_sequence.device, dtype=torch.long) for length in sample_lens],
                dim=0,
            ),
            "attention_mask": self._build_full_attention_masks(sample_lens, packed_sequence.device),
            "packed_und_token_indexes": (
                torch.cat(und_indexes, dim=0).long()
                if und_indexes
                else torch.empty((0,), device=packed_sequence.device, dtype=torch.long)
            ),
            "packed_action_indexes": torch.cat(action_indexes, dim=0).long(),
            "batch_size": batch_size,
            "action_len": action_len,
        }

    def forward(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        packed = self._pack_inputs(
            action_tokens=action_tokens,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )

        extra_inputs = {}
        if self.use_moe:
            extra_inputs.update(
                packed_und_token_indexes=packed["packed_und_token_indexes"],
                packed_gen_token_indexes=packed["packed_action_indexes"],
            )

        hidden = self.language_model(
            packed_sequence=packed["packed_sequence"],
            sample_lens=packed["sample_lens"],
            attention_mask=packed["attention_mask"],
            packed_position_ids=packed["packed_position_ids"],
            mode_forward="validation",
            **extra_inputs,
        )
        action_hidden = hidden[packed["packed_action_indexes"]].reshape(
            packed["batch_size"],
            packed["action_len"],
            self.hidden_size,
        )
        return self.action_head(self.action_norm(action_hidden))


class FastWAMLanceActionMoT(nn.Module):
    """FastWAM action model using a Lance MoT backbone with an explicit action branch."""

    def __init__(
        self,
        lance,
        tokenizer,
        action_dim: int,
        context_dim: int,
        proprio_dim: Optional[int] = None,
        freq_dim: int = 256,
        max_position_embeddings: int = 8192,
        dropout: float = 0.0,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_action: float = 1.0,
    ):
        super().__init__()
        self.lance = lance
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.action_dim = int(action_dim)
        self.context_dim = int(context_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        self.loss_lambda_action = float(loss_lambda_action)

        hidden_size = int(lance.config.llm_config.hidden_size)
        self.hidden_size = hidden_size
        self.dit = LanceActionMoTDenoiser(
            language_model=lance.language_model,
            action_dim=self.action_dim,
            context_dim=self.context_dim,
            hidden_size=hidden_size,
            freq_dim=freq_dim,
            max_position_embeddings=max_position_embeddings,
            dropout=dropout,
        )
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.context_dim)
        else:
            self.proprio_encoder = None

        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        self.to(self.device, dtype=self.torch_dtype)

    @classmethod
    def from_lance_pretrained(
        cls,
        *,
        lance_code_path: str,
        model_path: str,
        action_dim: int,
        context_dim: int,
        proprio_dim: Optional[int] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        freq_dim: int = 256,
        max_position_embeddings: int = 8192,
        dropout: float = 0.0,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_action: float = 1.0,
        skip_lance_load_from_pretrain: bool = False,
        lance_loader: Optional[dict[str, Any]] = None,
    ):
        lance, tokenizer = _load_lance_from_codebase(
            lance_code_path=lance_code_path,
            model_path=model_path,
            device=device,
            torch_dtype=torch_dtype,
            skip_lance_load_from_pretrain=skip_lance_load_from_pretrain,
            **dict(lance_loader or {}),
        )
        model = cls(
            lance=lance,
            tokenizer=tokenizer,
            action_dim=action_dim,
            context_dim=context_dim,
            proprio_dim=proprio_dim,
            freq_dim=freq_dim,
            max_position_embeddings=max_position_embeddings,
            dropout=dropout,
            device=device,
            torch_dtype=torch_dtype,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "lance_code_path": str(Path(lance_code_path).expanduser().resolve()),
            "lance_model_path": str(Path(model_path).expanduser().resolve()),
        }
        return model

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.tokenizer is None:
            raise ValueError("Prompt inference requires a Lance tokenizer; provide precomputed context instead.")
        if isinstance(prompt, str):
            prompt = [prompt]
        encoded = self.tokenizer(
            list(prompt),
            return_tensors="pt",
            padding=True,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device, dtype=torch.bool)
        embeds = self.lance.language_model.model.embed_tokens(input_ids).to(dtype=self.torch_dtype)
        return embeds, attention_mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if context.shape[-1] != self.context_dim:
            raise ValueError(
                "`proprio` conditioning with raw Lance prompt embeddings requires precomputed context "
                f"of dim {self.context_dim}; got context dim {context.shape[-1]}."
            )
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be [B,D], got {tuple(proprio.shape)}")
        if proprio.shape[0] != context.shape[0]:
            raise ValueError(f"`proprio` batch size must be {context.shape[0]}, got {proprio.shape[0]}")
        if proprio.shape[-1] != self.proprio_dim:
            raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[-1]}")
        token = self.proprio_encoder(proprio.to(device=self.device, dtype=self.torch_dtype)).unsqueeze(1)
        mask = torch.ones((context.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return torch.cat([context, token], dim=1), torch.cat([context_mask, mask], dim=1)

    def _prepare_context(
        self,
        *,
        prompt: Optional[Union[str, Sequence[str]]] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt is not None and (context is not None or context_mask is not None):
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if prompt is not None:
            context, context_mask = self.encode_prompt(prompt)
        elif context is None or context_mask is None:
            raise ValueError("Provide either `prompt` or both `context` and `context_mask`.")
        else:
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if context.ndim != 3:
            raise ValueError(f"`context` must be [B,L,D], got {tuple(context.shape)}")
        if context_mask.ndim != 2 or context_mask.shape != context.shape[:2]:
            raise ValueError(
                "`context_mask` must match context [B,L], "
                f"got {tuple(context_mask.shape)} vs {tuple(context.shape[:2])}"
            )

        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 3:
                proprio = proprio[:, 0, :]
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
            context, context_mask = self._append_proprio_to_context(context, context_mask, proprio)
        return context, context_mask

    def training_loss(self, sample, tiled: bool = False):
        del tiled
        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAMLanceActionMoT training.")
        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be [B,T,D], got {tuple(action.shape)}")
        if action.shape[-1] != self.action_dim:
            raise ValueError(f"Action dim mismatch: expected {self.action_dim}, got {action.shape[-1]}")
        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(f"`sample['action_is_pad']` must be [B,T], got {tuple(action_is_pad.shape)}")
            if action_is_pad.shape[0] != action.shape[0] or action_is_pad.shape[1] != action.shape[1]:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({action.shape[0]}, {action.shape[1]})"
                )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context, context_mask = self._prepare_context(
            context=sample.get("context"),
            context_mask=sample.get("context_mask"),
            proprio=sample.get("proprio"),
        )

        batch_size = action.shape[0]
        noise = torch.randn_like(action)
        timestep = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise, timestep)
        target = self.train_action_scheduler.training_target(action, noise, timestep)
        pred = self.dit(noisy_action, timestep, context, context_mask)

        loss_token = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
            valid = (~action_is_pad).to(device=loss_token.device, dtype=loss_token.dtype)
            loss_per_sample = (loss_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            loss_per_sample = loss_token.mean(dim=1)
        weight = self.train_action_scheduler.training_weight(timestep).to(
            device=loss_per_sample.device,
            dtype=loss_per_sample.dtype,
        )
        loss_action = (loss_per_sample * weight).mean()
        loss_total = self.loss_lambda_action * loss_action
        return loss_total, {"loss_action": float(loss_total.detach().item())}

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: Optional[torch.Tensor] = None,
        action_horizon: int = 1,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        del input_image, negative_prompt, text_cfg_scale, tiled
        self.eval()
        context, context_mask = self._prepare_context(
            prompt=prompt,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
        )
        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (context.shape[0], int(action_horizon), self.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        timesteps, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(timesteps, deltas):
            timestep = step_t.expand(context.shape[0]).to(device=self.device, dtype=latents_action.dtype)
            pred = self.dit(latents_action, timestep, context, context_mask)
            latents_action = self.infer_action_scheduler.step(pred, step_delta, latents_action)

        return {"action": latents_action[0].detach().cpu().float()}

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "dit": self.dit.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        if "dit" not in payload:
            raise ValueError(f"FastWAMLanceActionMoT checkpoint missing `dit` key: {path}")
        self.dit.load_state_dict(payload["dit"], strict=False)
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
