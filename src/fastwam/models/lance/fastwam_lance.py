import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from fastwam.models.wan22.wan_video_dit import sinusoidal_embedding_1d
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class TensorMaskList(list):
    def to(self, *args, **kwargs):
        return TensorMaskList([mask.to(*args, **kwargs) for mask in self])


def _create_fastwam_lance_block_mask(
    *,
    sample_lens: list[int],
    context_lens: list[int],
    video_len: int,
    first_frame_video_len: int,
    device: torch.device,
    num_heads: int,
    block_size: int = 128,
):
    """Build the FastWAM Lance packed attention mask for flex attention.

    The packed sequence is [context][video][action]:
    - context tokens stay a conditioning prefix and cannot attend to video/action tokens;
    - video tokens attend to context and all video tokens, matching Lance's noise-token DiT path;
    - action tokens attend to context, action, and first-frame video tokens only.
    """
    if len(sample_lens) != len(context_lens):
        raise ValueError("`sample_lens` and `context_lens` must have the same length.")
    if not sample_lens:
        raise ValueError("Cannot build a block mask for an empty packed batch.")

    sample_ids = []
    video_starts_by_token = []
    first_frame_video_ends_by_token = []
    action_starts_by_token = []
    offset = 0
    for sample_idx, (sample_len, context_len) in enumerate(zip(sample_lens, context_lens), start=1):
        video_start = offset + int(context_len)
        action_start = video_start + int(video_len)
        first_frame_video_end = video_start + int(first_frame_video_len)
        sample_ids.extend([sample_idx] * int(sample_len))
        video_starts_by_token.extend([video_start] * int(sample_len))
        first_frame_video_ends_by_token.extend([first_frame_video_end] * int(sample_len))
        action_starts_by_token.extend([action_start] * int(sample_len))
        offset += int(sample_len)

    sample_ids = torch.tensor(sample_ids, device=device, dtype=torch.long)
    video_starts_by_token = torch.tensor(video_starts_by_token, device=device, dtype=torch.long)
    first_frame_video_ends_by_token = torch.tensor(
        first_frame_video_ends_by_token,
        device=device,
        dtype=torch.long,
    )
    action_starts_by_token = torch.tensor(action_starts_by_token, device=device, dtype=torch.long)
    total_len = int(offset)

    def mask_mod(b, h, q_idx, kv_idx):
        del b, h
        same_sample = sample_ids[q_idx] == sample_ids[kv_idx]

        q_video_start = video_starts_by_token[q_idx]
        q_action_start = action_starts_by_token[q_idx]
        kv_action_start = action_starts_by_token[kv_idx]
        kv_first_frame_video_end = first_frame_video_ends_by_token[kv_idx]

        query_is_context = q_idx < q_video_start
        key_is_video_or_action = kv_idx >= q_video_start
        query_before_action = q_idx < q_action_start
        key_is_action = kv_idx >= kv_action_start
        query_is_action = q_idx >= q_action_start
        key_is_non_first_frame_video = (kv_idx >= kv_first_frame_video_end) & (kv_idx < kv_action_start)

        return (
            same_sample
            & ~(query_is_context & key_is_video_or_action)
            & ~(query_before_action & key_is_action)
            & ~(query_is_action & key_is_non_first_frame_video)
        )

    return create_block_mask(
        mask_mod,
        B=1,
        H=int(num_heads),
        Q_LEN=total_len,
        KV_LEN=total_len,
        device=device,
        BLOCK_SIZE=block_size,
        _compile=True,
    )


def _prepend_import_path(path: str | os.PathLike[str]) -> Path:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Lance code path does not exist: {root}")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError("Loading Lance checkpoints requires `safetensors`.") from exc
    return load_file(str(path), device="cpu")


def _validate_lance_connector_shape(lance, state_dict: dict[str, torch.Tensor], ckpt_path: Path) -> None:
    vae2llm_weight = state_dict.get("vae2llm.weight")
    llm2vae_weight = state_dict.get("llm2vae.weight")
    llm2vae_bias = state_dict.get("llm2vae.bias")
    if vae2llm_weight is None and llm2vae_weight is None and llm2vae_bias is None:
        return

    current_dim = int(getattr(lance, "patch_latent_dim", -1))
    checkpoint_dims = {
        "vae2llm.weight": None if vae2llm_weight is None else int(vae2llm_weight.shape[1]),
        "llm2vae.weight": None if llm2vae_weight is None else int(llm2vae_weight.shape[0]),
        "llm2vae.bias": None if llm2vae_bias is None else int(llm2vae_bias.shape[0]),
    }
    expected_dims = {dim for dim in checkpoint_dims.values() if dim is not None}
    if len(expected_dims) == 1 and current_dim in expected_dims:
        return

    latent_patch_size = tuple(int(v) for v in getattr(lance, "latent_patch_size", ()))
    latent_channel = int(getattr(lance, "latent_channel", -1))
    raise ValueError(
        "Lance checkpoint connector shape mismatch before loading "
        f"{ckpt_path}: checkpoint patch_latent_dim={sorted(expected_dims)}, "
        f"current patch_latent_dim={current_dim}. Current Lance settings are "
        f"vae_z_channels={latent_channel}, latent_patch_size={latent_patch_size}. "
        "Use a Lance checkpoint trained with these VAE latent settings, or set "
        "`model.lance_loader.vae_z_channels` and `model.lance_loader.latent_patch_size` "
        "to match the checkpoint."
    )


def _load_lance_from_codebase(
    *,
    lance_code_path: str,
    model_path: str,
    device: str,
    torch_dtype: torch.dtype,
    layer_module: str = "Qwen2MoTDecoderLayer",
    llm_qk_norm: bool = True,
    llm_qk_norm_und: bool = True,
    llm_qk_norm_gen: bool = True,
    tie_word_embeddings: bool = False,
    freeze_und: bool = False,
    visual_gen: bool = False,
    visual_und: bool = False,
    max_num_frames: int = 33,
    max_latent_size: int = 64,
    vae_z_channels: int = 48,
    latent_patch_size: tuple[int, int, int] = (1, 1, 1),
    vit_max_num_patch_per_side: int = 70,
    connector_act: str = "gelu_pytorch_tanh",
    interpolate_pos: bool = False,
    apply_qwen_2_5_vl_pos_emb: bool = False,
    apply_chat_template: bool = False,
    vae_model_type: str = "wan",
    copy_init_moe: bool = True,
    use_flex: bool = True,
    num_replicate: int = 1,
    num_shard: int = 1,
    use_task_embedding: bool = False,
    use_modality_embedding: bool = False,
    timestep_shift: float = 1.0,
    use_gradient_checkpointing: bool = True,
    skip_lance_load_from_pretrain: bool = False,
):
    _prepend_import_path(lance_code_path)

    from common.utils.misc import AutoEncoderParams
    from config.config_factory import TrainingArguments
    from modeling.lance.lance import Lance, LanceConfig
    from modeling.lance.qwen2_navit import Qwen2ForCausalLM
    from modeling.qwen2.configuration_qwen2 import Qwen2Config
    from modeling.qwen2.tokenization_qwen2 import Qwen2Tokenizer

    model_dir = Path(model_path).expanduser().resolve()
    llm_config_path = model_dir / "llm_config.json"
    if not llm_config_path.is_file():
        raise FileNotFoundError(f"Lance LLM config not found: {llm_config_path}")

    llm_config = Qwen2Config.from_json_file(str(llm_config_path))
    llm_config.layer_module = layer_module
    llm_config.qk_norm = llm_qk_norm
    llm_config.qk_norm_und = llm_qk_norm_und
    llm_config.qk_norm_gen = llm_qk_norm_gen
    llm_config.tie_word_embeddings = tie_word_embeddings
    llm_config.freeze_und = freeze_und
    llm_config.apply_qwen_2_5_vl_pos_emb = apply_qwen_2_5_vl_pos_emb

    language_model = Qwen2ForCausalLM(llm_config)
    language_model.model.gradient_checkpointing = bool(use_gradient_checkpointing)
    if copy_init_moe:
        language_model.init_moe()
    training_args = TrainingArguments(
        apply_chat_template=apply_chat_template,
        apply_qwen_2_5_vl_pos_emb=apply_qwen_2_5_vl_pos_emb,
        vae_model_type=vae_model_type,
        visual_gen=visual_gen,
        visual_und=visual_und,
        freeze_und=freeze_und,
        copy_init_moe=copy_init_moe,
        use_flex=use_flex,
        num_replicate=num_replicate,
        num_shard=num_shard,
        use_task_embedding=use_task_embedding,
        use_modality_embedding=use_modality_embedding,
        timestep_shift=timestep_shift,
    )

    vae_config = None
    if visual_gen:
        # LanceConfig only needs VAE shape metadata when visual_gen is enabled.
        vae_config = AutoEncoderParams(
            z_channels=vae_z_channels,
            downsample_spatial=16,
            downsample_temporal=4,
        )

    config = LanceConfig(
        visual_gen=visual_gen,
        visual_und=visual_und,
        llm_config=llm_config,
        vit_config=None,
        vae_config=vae_config,
        latent_patch_size=tuple(latent_patch_size),
        max_num_frames=max_num_frames,
        max_latent_size=max_latent_size,
        vit_max_num_patch_per_side=vit_max_num_patch_per_side,
        connector_act=connector_act,
        interpolate_pos=interpolate_pos,
        timestep_shift=timestep_shift,
    )
    lance = Lance(
        language_model=language_model,
        vit_model=None,
        config=config,
        training_args=training_args,
    )

    tokenizer = None
    try:
        tokenizer = Qwen2Tokenizer.from_pretrained(str(model_dir))
    except Exception as exc:  # tokenizer is optional for precomputed-context training
        logger.warning("Could not load Lance tokenizer from %s: %s", model_dir, exc)

    if not skip_lance_load_from_pretrain:
        ckpt_path = model_dir / "model.safetensors"
        ema_path = model_dir / "ema.safetensors"
        if not ckpt_path.is_file() and ema_path.is_file():
            ckpt_path = ema_path
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No Lance checkpoint found in {model_dir}; expected model.safetensors or ema.safetensors."
            )
        state_dict = _load_safetensors(ckpt_path)
        _validate_lance_connector_shape(lance, state_dict, ckpt_path)
        state_dict.pop("latent_pos_embed.pos_embed", None)
        msg = lance.load_state_dict(state_dict, strict=False)
        logger.info("Loaded Lance checkpoint from %s: %s", ckpt_path, msg)
        state_dict.clear()
    else:
        logger.warning("Skipping Lance checkpoint load; initializing Lance backbone randomly.")

    lance.to(device=device, dtype=torch_dtype)
    return lance, tokenizer


class LanceActionDenoiser(nn.Module):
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

        self.context_projection = (
            nn.Identity()
            if self.context_dim == self.hidden_size
            else nn.Linear(self.context_dim, self.hidden_size)
        )
        self.action_encoder = nn.Linear(self.action_dim, self.hidden_size)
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

    def _build_dense_full_masks(self, sample_lens: list[int], device: torch.device) -> TensorMaskList:
        return TensorMaskList(
            [
                torch.zeros((length, length), dtype=torch.float32, device=device)
                for length in sample_lens
            ]
        )

    def forward(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if action_tokens.ndim != 3:
            raise ValueError(f"`action_tokens` must be [B,T,D], got {tuple(action_tokens.shape)}")
        if context.ndim != 3:
            raise ValueError(f"`context` must be [B,L,D], got {tuple(context.shape)}")
        if action_tokens.shape[0] != context.shape[0]:
            raise ValueError("Batch mismatch between action tokens and context.")
        if context.shape[-1] not in (self.context_dim, self.hidden_size):
            raise ValueError(
                f"`context` last dim must be {self.context_dim} or {self.hidden_size}, got {context.shape[-1]}"
            )
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be [B] or [1], got {tuple(timestep.shape)}")

        batch_size, action_len, _ = action_tokens.shape
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(f"`timestep` length must be {batch_size}, got {timestep.shape[0]}")

        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        else:
            context_mask = context_mask.to(device=context.device, dtype=torch.bool)

        if context.shape[-1] == self.hidden_size:
            context_emb = context
        else:
            context_emb = self.context_projection(context)
        action_emb = self.action_encoder(action_tokens)
        time_emb = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep)).unsqueeze(1)
        action_emb = action_emb + time_emb

        packed_chunks: list[torch.Tensor] = []
        sample_lens: list[int] = []
        action_indexes: list[torch.Tensor] = []
        und_indexes: list[torch.Tensor] = []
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
                und_indexes.append(
                    torch.arange(offset, offset + valid_context.shape[0], device=chunk.device)
                )
            action_indexes.append(
                torch.arange(
                    offset + valid_context.shape[0],
                    offset + valid_context.shape[0] + action_len,
                    device=chunk.device,
                )
            )
            offset += int(chunk.shape[0])

        packed_sequence = self.dropout(torch.cat(packed_chunks, dim=0))
        packed_position_ids = torch.cat(
            [
                torch.arange(length, device=packed_sequence.device, dtype=torch.long)
                for length in sample_lens
            ],
            dim=0,
        )
        attention_mask = self._build_dense_full_masks(sample_lens, packed_sequence.device)
        packed_action_indexes = torch.cat(action_indexes, dim=0).long()

        extra_inputs = {}
        if self.use_moe:
            if und_indexes:
                packed_und_token_indexes = torch.cat(und_indexes, dim=0).long()
            else:
                packed_und_token_indexes = packed_action_indexes.new_zeros((0,))
            extra_inputs.update(
                packed_und_token_indexes=packed_und_token_indexes,
                packed_gen_token_indexes=packed_action_indexes,
            )

        hidden = self.language_model(
            packed_sequence=packed_sequence,
            sample_lens=sample_lens,
            attention_mask=attention_mask,
            packed_position_ids=packed_position_ids,
            mode_forward="validation",
            **extra_inputs,
        )
        action_hidden = hidden[packed_action_indexes].reshape(batch_size, action_len, self.hidden_size)
        return self.action_head(self.action_norm(action_hidden))


class LanceUncondDenoiser(nn.Module):
    """Lance uncond world model with video and action denoising heads."""

    def __init__(
        self,
        lance,
        action_dim: int,
        context_dim: int,
        hidden_size: int,
        freq_dim: int = 256,
        max_position_embeddings: int = 8192,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not bool(getattr(lance.config, "visual_gen", False)):
            raise ValueError("FastWAMLance uncond training requires Lance `visual_gen=true`.")
        self.lance = lance
        self.action_dim = int(action_dim)
        self.context_dim = int(context_dim)
        self.hidden_size = int(hidden_size)
        self.freq_dim = int(freq_dim)
        self.max_position_embeddings = int(max_position_embeddings)

        self.context_projection = (
            nn.Identity()
            if self.context_dim == self.hidden_size
            else nn.Sequential(
                nn.Linear(self.context_dim, self.hidden_size),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
        )
        self.action_encoder = nn.Linear(self.action_dim, self.hidden_size)
        self.action_time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.action_norm = nn.LayerNorm(self.hidden_size)
        self.action_head = nn.Linear(self.hidden_size, self.action_dim)
        self.dropout = nn.Dropout(float(dropout))

    @property
    def use_moe(self) -> bool:
        return bool(getattr(self.lance, "use_moe", False))

    @staticmethod
    def _dense_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((length, length), dtype=torch.float32, device=device)

    def _patchify_video_latents(self, latents_video: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        if latents_video.ndim != 5:
            raise ValueError(f"`latents_video` must be [B,C,T,H,W], got {tuple(latents_video.shape)}")
        pt, ph, pw = self.lance.latent_patch_size
        batch_size, channels, latent_t, latent_h, latent_w = latents_video.shape
        if latent_t % pt != 0 or latent_h % ph != 0 or latent_w % pw != 0:
            raise ValueError(
                "Latent shape must be divisible by Lance latent patch size: "
                f"latent={(latent_t, latent_h, latent_w)} patch={(pt, ph, pw)}"
            )
        patch_t, patch_h, patch_w = latent_t // pt, latent_h // ph, latent_w // pw
        latents = latents_video.permute(0, 2, 3, 4, 1).contiguous()
        patches = latents.view(batch_size, patch_t, pt, patch_h, ph, patch_w, pw, channels)
        patches = patches.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        patches = patches.view(batch_size, patch_t * patch_h * patch_w, pt * ph * pw * channels)
        expected_dim = int(self.lance.patch_latent_dim)
        if patches.shape[-1] != expected_dim:
            raise ValueError(f"Patched latent dim mismatch: got {patches.shape[-1]}, expected {expected_dim}.")
        return patches, (patch_t, patch_h, patch_w)

    def _unpatchify_video_latents(
        self,
        patches: torch.Tensor,
        grid: tuple[int, int, int],
        channels: int,
    ) -> torch.Tensor:
        if patches.ndim != 3:
            raise ValueError(f"`patches` must be [B,N,D], got {tuple(patches.shape)}")
        pt, ph, pw = self.lance.latent_patch_size
        patch_t, patch_h, patch_w = grid
        batch_size = patches.shape[0]
        expected_len = patch_t * patch_h * patch_w
        expected_dim = pt * ph * pw * channels
        if patches.shape[1] != expected_len or patches.shape[2] != expected_dim:
            raise ValueError(
                "Patch shape mismatch for unpatchify: "
                f"got={tuple(patches.shape)} expected=({batch_size}, {expected_len}, {expected_dim})."
            )
        latents = patches.view(batch_size, patch_t, patch_h, patch_w, pt, ph, pw, channels)
        latents = latents.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        return latents.view(batch_size, channels, patch_t * pt, patch_h * ph, patch_w * pw)

    def _video_position_ids(self, shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
        patch_t, patch_h, patch_w = shape
        max_t = int(self.lance.max_num_latent_frames)
        max_size = int(self.lance.max_latent_size)
        if patch_t > max_t or patch_h > max_size or patch_w > max_size:
            raise ValueError(
                "Video latent patch grid exceeds Lance positional embedding range: "
                f"grid={(patch_t, patch_h, patch_w)} max={(max_t, max_size, max_size)}"
            )
        ids = []
        for t in range(patch_t):
            for h in range(patch_h):
                for w in range(patch_w):
                    ids.append(t * max_size * max_size + h * max_size + w)
        return torch.tensor(ids, device=device, dtype=torch.long)

    def forward(
        self,
        *,
        latents_video: torch.Tensor,
        timestep_video: torch.Tensor,
        action_tokens: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = latents_video.shape[0]
        if action_tokens.ndim != 3 or action_tokens.shape[0] != batch_size:
            raise ValueError("`action_tokens` must be [B,T,D] and match video batch size.")
        if context.ndim != 3 or context.shape[0] != batch_size:
            raise ValueError("`context` must be [B,L,D] and match video batch size.")
        if timestep_video.shape[0] == 1 and batch_size > 1:
            timestep_video = timestep_video.expand(batch_size)
        if timestep_action.shape[0] == 1 and batch_size > 1:
            timestep_action = timestep_action.expand(batch_size)
        if timestep_video.shape[0] != batch_size or timestep_action.shape[0] != batch_size:
            raise ValueError("Timestep batch size mismatch.")

        if context_mask is None:
            context_mask = torch.ones((batch_size, context.shape[1]), dtype=torch.bool, device=context.device)
        else:
            context_mask = context_mask.to(device=context.device, dtype=torch.bool)

        video_patches, video_grid = self._patchify_video_latents(latents_video)
        video_pos_ids = self._video_position_ids(video_grid, latents_video.device)
        video_len = video_patches.shape[1]
        action_len = action_tokens.shape[1]
        first_frame_video_len = video_grid[1] * video_grid[2]

        context_emb = context if context.shape[-1] == self.hidden_size else self.context_projection(context)
        video_emb = self.lance.vae2llm(video_patches)
        video_emb = video_emb + self.lance.time_embedder(timestep_video).unsqueeze(1)
        video_emb = video_emb + self.lance.latent_pos_embed(video_pos_ids).unsqueeze(0)
        action_emb = self.action_encoder(action_tokens)
        action_emb = action_emb + self.action_time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep_action)
        ).unsqueeze(1)

        packed_chunks: list[torch.Tensor] = []
        sample_lens: list[int] = []
        packed_position_ids: list[torch.Tensor] = []
        und_indexes: list[torch.Tensor] = []
        gen_indexes: list[torch.Tensor] = []
        video_indexes: list[torch.Tensor] = []
        action_indexes: list[torch.Tensor] = []
        context_lens: list[int] = []
        offset = 0
        for batch_idx in range(batch_size):
            valid_context = context_emb[batch_idx][context_mask[batch_idx]]
            context_len = valid_context.shape[0]
            chunk = torch.cat([valid_context, video_emb[batch_idx], action_emb[batch_idx]], dim=0)
            seq_len = chunk.shape[0]
            if seq_len > self.max_position_embeddings:
                raise ValueError(
                    f"Packed Lance sequence length {seq_len} exceeds max_position_embeddings="
                    f"{self.max_position_embeddings}."
                )

            video_start = context_len
            action_start = context_len + video_len

            packed_chunks.append(chunk)
            sample_lens.append(int(seq_len))
            context_lens.append(int(context_len))
            packed_position_ids.append(torch.arange(seq_len, device=chunk.device, dtype=torch.long))
            if context_len > 0:
                und_indexes.append(torch.arange(offset, offset + context_len, device=chunk.device))
            current_video_indexes = torch.arange(offset + video_start, offset + action_start, device=chunk.device)
            current_action_indexes = torch.arange(offset + action_start, offset + seq_len, device=chunk.device)
            video_indexes.append(current_video_indexes)
            action_indexes.append(current_action_indexes)
            gen_indexes.extend([current_video_indexes, current_action_indexes])
            offset += int(seq_len)

        packed_sequence = self.dropout(torch.cat(packed_chunks, dim=0))
        packed_position_ids_tensor = torch.cat(packed_position_ids, dim=0)
        packed_video_indexes = torch.cat(video_indexes, dim=0).long()
        packed_action_indexes = torch.cat(action_indexes, dim=0).long()
        extra_inputs = {}
        if self.use_moe:
            packed_und_token_indexes = (
                torch.cat(und_indexes, dim=0).long()
                if und_indexes
                else packed_video_indexes.new_zeros((0,))
            )
            packed_gen_token_indexes = torch.cat(gen_indexes, dim=0).long()
            extra_inputs.update(
                packed_und_token_indexes=packed_und_token_indexes,
                packed_gen_token_indexes=packed_gen_token_indexes,
            )
        num_heads = int(getattr(self.lance.language_model.config, "num_attention_heads"))
        attention_mask = _create_fastwam_lance_block_mask(
            sample_lens=sample_lens,
            context_lens=context_lens,
            video_len=video_len,
            first_frame_video_len=first_frame_video_len,
            device=packed_sequence.device,
            num_heads=num_heads,
        )

        hidden = self.lance.language_model(
            packed_sequence=packed_sequence,
            sample_lens=sample_lens,
            attention_mask=attention_mask,
            packed_position_ids=packed_position_ids_tensor,
            mode_forward="validation",
            **extra_inputs,
        )
        pred_video = self.lance.llm2vae(hidden[packed_video_indexes]).reshape(
            batch_size, video_len, int(self.lance.patch_latent_dim)
        )
        pred_action = self.action_head(self.action_norm(hidden[packed_action_indexes])).reshape(
            batch_size, action_len, self.action_dim
        )
        return pred_video, pred_action


class FastWAMLance(nn.Module):
    """FastWAM uncond world model backed by Lance's generative LLM."""

    def __init__(
        self,
        lance,
        vae,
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
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
    ):
        super().__init__()
        self.vae = vae
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.action_dim = int(action_dim)
        self.context_dim = int(context_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)

        hidden_size = int(lance.config.llm_config.hidden_size)
        self.hidden_size = hidden_size
        self.dit = LanceUncondDenoiser(
            lance=lance,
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
        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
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
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        skip_lance_load_from_pretrain: bool = False,
        lance_loader: Optional[dict[str, Any]] = None,
    ):
        lance_loader = dict(lance_loader or {})
        lance_loader["visual_gen"] = True
        lance, tokenizer = _load_lance_from_codebase(
            lance_code_path=lance_code_path,
            model_path=model_path,
            device=device,
            torch_dtype=torch_dtype,
            skip_lance_load_from_pretrain=skip_lance_load_from_pretrain,
            **lance_loader,
        )
        from fastwam.models.wan22.helpers.loader import (
            _load_registered_model,
            _resolve_configs,
        )

        _, _, vae_config, _ = _resolve_configs(
            model_id="Wan-AI/Wan2.2-TI2V-5B",
            tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B",
            redirect_common_files=True,
            vae_origin_file_pattern="Wan2.2_VAE.pth",
        )
        vae_config.download_if_necessary()
        vae = _load_registered_model(
            vae_config.path,
            "wan_video_vae",
            torch_dtype=torch_dtype,
            device=device,
        )
        model = cls(
            lance=lance,
            vae=vae,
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
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "lance_code_path": str(Path(lance_code_path).expanduser().resolve()),
            "lance_model_path": str(Path(model_path).expanduser().resolve()),
            "vae": str(vae_config.path),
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
        embeds = self.dit.lance.language_model.model.embed_tokens(input_ids).to(dtype=self.torch_dtype)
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

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        return self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

    @torch.no_grad()
    def _encode_input_image_latents_tensor(
        self,
        input_image: torch.Tensor,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device, dtype=self.torch_dtype)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        from PIL import Image

        video_tensor = self.vae.decode(
            latents,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def _compute_video_loss_per_sample(
        self,
        loss_token: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        latent_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        if loss_token.ndim == 3:
            loss_token = loss_token.mean(dim=2)
        if loss_token.ndim != 2:
            raise ValueError(f"`loss_token` must be [B,N] or [B,N,D], got {tuple(loss_token.shape)}")
        batch_size, num_tokens = loss_token.shape
        latent_t, latent_h, latent_w = latent_shape
        expected_tokens = latent_t * latent_h * latent_w
        if num_tokens != expected_tokens:
            raise ValueError(
                f"Video loss token count mismatch: got {num_tokens}, expected {expected_tokens} "
                f"from latent_shape={latent_shape}."
            )
        loss_token = loss_token.view(batch_size, latent_t, latent_h * latent_w)
        loss_step = loss_token.mean(dim=2)
        if image_is_pad is None:
            return loss_step.mean(dim=1)

        temporal_factor = int(getattr(self.vae, "temporal_downsample_factor", 4))
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )
        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        if video_is_pad.shape[1] != latent_t:
            raise ValueError(
                f"Video pad mask mismatch: mask latent steps={video_is_pad.shape[1]} vs latent_t={latent_t}."
            )
        valid = (~video_is_pad).to(device=loss_step.device, dtype=loss_step.dtype)
        return (loss_step * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def training_loss(self, sample, tiled: bool = False):
        if "video" not in sample:
            raise ValueError("`sample['video']` is required for FastWAMLance uncond training.")
        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAMLance training.")
        video = sample["video"]
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be [B,3,T,H,W], got {tuple(video.shape)}")
        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be [B,T,D], got {tuple(action.shape)}")
        if action.shape[-1] != self.action_dim:
            raise ValueError(f"Action dim mismatch: expected {self.action_dim}, got {action.shape[-1]}")
        batch_size = action.shape[0]
        if video.shape[0] != batch_size:
            raise ValueError(f"Batch mismatch between video and action: {video.shape[0]} vs {batch_size}")
        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(f"`sample['image_is_pad']` must be [B,T], got {tuple(image_is_pad.shape)}")
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != video.shape[2]:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {video.shape[2]})"
                )
        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(f"`sample['action_is_pad']` must be [B,T], got {tuple(action_is_pad.shape)}")
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action.shape[1]:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action.shape[1]})"
                )
        video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context, context_mask = self._prepare_context(
            context=sample.get("context"),
            context_mask=sample.get("context_mask"),
            proprio=sample.get("proprio"),
        )

        input_latents = self._encode_video_latents(video, tiled=tiled)
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        noisy_video = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)
        pred_video, pred_action = self.dit(
            latents_video=noisy_video,
            timestep_video=timestep_video,
            action_tokens=noisy_action,
            timestep_action=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        target_video_patches, video_grid = self.dit._patchify_video_latents(target_video)
        video_loss_token = F.mse_loss(
            pred_video.float(),
            target_video_patches.float(),
            reduction="none",
        ).mean(dim=2)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        loss_video_per_sample = self._compute_video_loss_per_sample(
            loss_token=video_loss_token,
            image_is_pad=image_is_pad,
            latent_shape=video_grid,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            device=loss_video_per_sample.device,
            dtype=loss_video_per_sample.dtype,
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
            valid = (~action_is_pad).to(device=loss_token.device, dtype=loss_token.dtype)
            loss_per_sample = (loss_token * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            loss_per_sample = loss_token.mean(dim=1)
        weight = self.train_action_scheduler.training_weight(timestep_action).to(
            device=loss_per_sample.device, dtype=loss_per_sample.dtype
        )
        loss_action = (loss_per_sample * weight).mean()
        loss_total = self.loss_lambda_video * loss_video + self.loss_lambda_action * loss_action
        return loss_total, {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        text_cfg_scale: float = 1.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        del action, text_cfg_scale, action_cfg_scale
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`input_image` spatial dims must be multiples of 16, got HxW=({height},{width})")
        if num_frames % 4 != 1:
            raise ValueError(f"`num_frames` must satisfy T % 4 == 1, got {num_frames}")

        context, context_mask = self._prepare_context(
            prompt=prompt,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
        )
        batch_size = context.shape[0]
        if batch_size != 1:
            raise ValueError(f"FastWAMLance eval currently expects batch size 1, got {batch_size}.")

        latent_t = (int(num_frames) - 1) // 4 + 1
        latent_h = height // 16
        latent_w = width // 16
        latent_channels = int(self.dit.lance.latent_channel)

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (batch_size, latent_channels, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (batch_size, int(action_horizon), self.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        first_frame_latents = self._encode_input_image_latents_tensor(input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.expand(batch_size).to(device=self.device, dtype=latents_video.dtype)
            timestep_action = step_t_action.expand(batch_size).to(device=self.device, dtype=latents_action.dtype)
            pred_video_patches, pred_action = self.dit(
                latents_video=latents_video,
                timestep_video=timestep_video,
                action_tokens=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
            )
            _, video_grid = self.dit._patchify_video_latents(latents_video)
            pred_video = self.dit._unpatchify_video_latents(
                pred_video_patches,
                video_grid,
                channels=latent_channels,
            )
            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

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
        del (
            prompt,
            input_image,
            action_horizon,
            proprio,
            context,
            context_mask,
            negative_prompt,
            text_cfg_scale,
            num_inference_steps,
            sigma_shift,
            seed,
            rand_device,
            tiled,
        )
        raise NotImplementedError(
            "FastWAMLance uncond training now uses joint video/action denoising; "
            "inference/evaluation needs a matching video+action sampler and is disabled in run.bash."
        )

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
            raise ValueError(f"FastWAMLance checkpoint missing `dit` key: {path}")
        self.dit.load_state_dict(payload["dit"], strict=False)
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
