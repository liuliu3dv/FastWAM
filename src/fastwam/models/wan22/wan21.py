from typing import Any

import torch

from .helpers.loader import load_wan22_ti2v_5b_components
from .wan22 import Wan22Core


def default_wan21_t2v_1_3b_dit_config() -> dict[str, Any]:
    """Default Wan2.1 T2V 1.3B DiT config for low-memory smoke validation."""
    return {
        "has_image_input": False,
        "patch_size": [1, 2, 2],
        "in_dim": 16,
        "hidden_dim": 1536,
        "ffn_dim": 8960,
        "freq_dim": 256,
        "text_dim": 4096,
        "out_dim": 16,
        "num_heads": 12,
        "attn_head_dim": 128,
        "num_layers": 30,
        "eps": 1.0e-6,
        "seperated_timestep": True,
        "require_clip_embedding": False,
        "require_vae_embedding": False,
        "fuse_vae_embedding_in_latents": True,
        "use_gradient_checkpointing": True,
        "video_attention_mask_mode": "first_frame_causal",
        "action_conditioned": False,
        "action_dim": 16,
        "action_group_causal_mask_mode": "group_diagonal",
    }


class Wan21Core(Wan22Core):
    """Standalone Wan2.1 T2V 1.3B core for lighter-weight validation."""

    @classmethod
    def from_wan21_t2v_1_3b_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        redirect_common_files: bool = True,
        dit_config: dict[str, Any] | None = None,
        train_shift: float = 5.0,
        infer_shift: float = 5.0,
        num_train_timesteps: int = 1000,
    ):
        if dit_config is None:
            dit_config = default_wan21_t2v_1_3b_dit_config()

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=dit_config,
            vae_origin_file_pattern="Wan2.1_VAE.pth",
        )
        model = cls(
            dit=components.dit,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            device=device,
            torch_dtype=torch_dtype,
            train_shift=train_shift,
            infer_shift=infer_shift,
            num_train_timesteps=num_train_timesteps,
        )
        model.model_paths = {
            "dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
        }
        return model

    @classmethod
    def from_pretrained(cls, **kwargs):
        return cls.from_wan21_t2v_1_3b_pretrained(**kwargs)
