from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import time

from .io import ModelConfig, hash_model_file, load_state_dict
from .state_dict_converters import (
    wan_video_vae_state_dict_converter,
)
from ..wan_video_dit import WanVideoDiT
from ..wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from ..rae_adapter import RAEVideoAutoencoder
from ..wan_video_vae import WanVideoVAE38
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)
SKIPPED_PRETRAIN_SENTINEL = "SKIPPED_PRETRAIN"


@dataclass
class Wan22LoadedComponents:
    dit: WanVideoDiT
    vae: torch.nn.Module
    text_encoder: WanTextEncoder | None
    tokenizer: HuggingfaceTokenizer | None
    dit_path: str
    vae_path: str
    text_encoder_path: str | None
    tokenizer_path: str | None


WAN22_MODEL_REGISTRY = [
    {
        # Example: ModelConfig(model_id="Wan-AI/Wan2.1-T2V-14B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth")
        "model_hash": "9c8818c2cbea55eca56c7b447df170da",
        "model_name": "wan_video_text_encoder",
        "model_class": WanTextEncoder,
    },
    {
        # Example: ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors")
        "model_hash": "1f5ab7703c6fc803fdded85ff040c316",
        "model_name": "wan_video_dit",
        "model_class": WanVideoDiT,
    },
    {
        # Example: ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth")
        "model_hash": "e1de6c02cdac79f8b739f4d3698cd216",
        "model_name": "wan_video_vae",
        "model_class": WanVideoVAE38,
        "state_dict_converter": wan_video_vae_state_dict_converter,
    },
]


def _interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    if tensor.shape[-1] == new_size:
        return tensor
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).to(torch.float32)
    flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return flat.reshape(*tensor.shape[:-1], new_size)


def _resize_tensor_to_shape(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(src.shape) == tuple(target_shape):
        return src

    out = src.to(torch.float32)
    while out.ndim < len(target_shape):
        out = out.unsqueeze(0)
    while out.ndim > len(target_shape):
        if out.shape[0] != 1:
            raise ValueError(
                f"Cannot reduce tensor rank for resize: src shape={tuple(src.shape)}, target={target_shape}"
            )
        out = out.squeeze(0)

    for dim, new_size in enumerate(target_shape):
        if out.shape[dim] == new_size:
            continue
        perm = [i for i in range(out.ndim) if i != dim] + [dim]
        inv_perm = [0] * out.ndim
        for i, p in enumerate(perm):
            inv_perm[p] = i
        out = out.permute(*perm).contiguous()
        prefix_shape = out.shape[:-1]
        out = _interpolate_last_dim(out, new_size)
        out = out.reshape(*prefix_shape, new_size).permute(*inv_perm).contiguous()

    if tuple(out.shape) != tuple(target_shape):
        raise ValueError(
            f"Resize produced wrong shape for tensor. src={tuple(src.shape)}, target={target_shape}, got={tuple(out.shape)}"
        )
    return out.to(dtype=src.dtype)


def _load_state_dict_with_resize(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    model_name: str,
) -> None:
    model_state = model.state_dict()
    merged_state = dict(model_state)
    resized_keys: list[str] = []
    missing_keys: list[str] = []
    unexpected_keys = sorted(set(state_dict) - set(model_state))
    for key, target in model_state.items():
        if key not in state_dict:
            missing_keys.append(key)
            continue
        value = state_dict[key]
        if tuple(value.shape) != tuple(target.shape):
            value = _resize_tensor_to_shape(value, tuple(target.shape))
            resized_keys.append(key)
        merged_state[key] = value.to(dtype=target.dtype)

    model.load_state_dict(merged_state, strict=False)
    if resized_keys:
        logger.info(
            "Resized %d tensors while loading %s: %s%s",
            len(resized_keys),
            model_name,
            resized_keys[:8],
            "..." if len(resized_keys) > 8 else "",
        )
    if missing_keys:
        logger.warning(
            "Missing %d tensors while loading %s; keeping model init for: %s%s",
            len(missing_keys),
            model_name,
            missing_keys[:8],
            "..." if len(missing_keys) > 8 else "",
        )
    if unexpected_keys:
        logger.warning(
            "Ignoring %d unexpected tensors while loading %s: %s%s",
            len(unexpected_keys),
            model_name,
            unexpected_keys[:8],
            "..." if len(unexpected_keys) > 8 else "",
        )


def _load_rae_dit_state_dict(path: str) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid RAE DiT checkpoint type from {path}: {type(payload)}")
    if "model_state" in payload and isinstance(payload["model_state"], dict):
        return payload["model_state"]
    if "state_dict" in payload and isinstance(payload["state_dict"], dict):
        return payload["state_dict"]
    return payload


def _resize_rae_patch_embedding_weight(
    src: torch.Tensor,
    target_shape: tuple[int, ...],
) -> torch.Tensor:
    if src.ndim != 4 or len(target_shape) != 5:
        raise ValueError(
            f"Expected RAE patch weight [O,I,H,W] -> target [O,I,T,H,W], got {tuple(src.shape)} -> {target_shape}"
        )
    target_out, target_in, target_t, target_h, target_w = target_shape
    base = src.unsqueeze(2)
    base = _resize_tensor_to_shape(base, (target_out, target_in, 1, 1, 1))
    patch_volume = max(target_t * target_h * target_w, 1)
    expanded = base.expand(target_out, target_in, target_t, target_h, target_w).clone()
    return (expanded / patch_volume).to(dtype=src.dtype)


def _resize_rae_head_weight(
    src: torch.Tensor,
    target_shape: tuple[int, ...],
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    if src.ndim != 2 or len(target_shape) != 2:
        raise ValueError(
            f"Expected RAE head weight [O,I] -> target [O,I], got {tuple(src.shape)} -> {target_shape}"
        )
    patch_volume = max(int(patch_size[0]) * int(patch_size[1]) * int(patch_size[2]), 1)
    target_out, target_in = target_shape
    if target_out % patch_volume != 0:
        raise ValueError(
            f"Target out dim must be divisible by patch volume {patch_volume}, got {target_out}"
        )
    base_out = target_out // patch_volume
    resized = _resize_tensor_to_shape(src, (base_out, target_in))
    return torch.cat([resized] * patch_volume, dim=0).to(dtype=src.dtype)


def _resize_rae_head_bias(
    src: torch.Tensor,
    target_shape: tuple[int, ...],
    patch_size: tuple[int, int, int],
) -> torch.Tensor:
    if src.ndim != 1 or len(target_shape) != 1:
        raise ValueError(
            f"Expected RAE head bias [O] -> target [O], got {tuple(src.shape)} -> {target_shape}"
        )
    patch_volume = max(int(patch_size[0]) * int(patch_size[1]) * int(patch_size[2]), 1)
    target_out = target_shape[0]
    if target_out % patch_volume != 0:
        raise ValueError(
            f"Target out dim must be divisible by patch volume {patch_volume}, got {target_out}"
        )
    base_out = target_out // patch_volume
    resized = _resize_tensor_to_shape(src, (base_out,))
    return torch.cat([resized] * patch_volume, dim=0).to(dtype=src.dtype)


def _split_qkv(src_weight: torch.Tensor, src_bias: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if src_weight.ndim != 2 or src_weight.shape[0] % 3 != 0:
        raise ValueError(f"Expected fused qkv weight [3H, H], got {tuple(src_weight.shape)}")
    q_w, k_w, v_w = src_weight.chunk(3, dim=0)
    if src_bias is None:
        return q_w, k_w, v_w, None, None, None
    if src_bias.ndim != 1 or src_bias.shape[0] % 3 != 0:
        raise ValueError(f"Expected fused qkv bias [3H], got {tuple(src_bias.shape)}")
    q_b, k_b, v_b = src_bias.chunk(3, dim=0)
    return q_w, k_w, v_w, q_b, k_b, v_b


def _resize_rae_ffn_in_weight(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if src.ndim != 2 or src.shape[0] % 2 != 0:
        raise ValueError(f"Expected SwiGLU w12 weight [2H, D], got {tuple(src.shape)}")
    return _resize_tensor_to_shape(src, target_shape)


def _resize_rae_ffn_in_bias(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if src.ndim != 1 or src.shape[0] % 2 != 0:
        raise ValueError(f"Expected SwiGLU w12 bias [2H], got {tuple(src.shape)}")
    return _resize_tensor_to_shape(src, target_shape)


def _resize_rae_head_modulation(
    src_bias: torch.Tensor,
    target_shape: tuple[int, ...],
) -> torch.Tensor:
    if src_bias.ndim != 1 or len(target_shape) != 3:
        raise ValueError(f"Expected final layer bias [2H] -> target [1,2,H], got {tuple(src_bias.shape)} -> {target_shape}")
    _, num_chunks, hidden_dim = target_shape
    resized = _resize_tensor_to_shape(src_bias, (num_chunks, hidden_dim))
    return resized.unsqueeze(0).to(dtype=src_bias.dtype)


def _build_rae_full_overlay(
    model: WanVideoDiT,
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    model_state = model.state_dict()
    patch_size = tuple(int(v) for v in model.patch_size)
    overlay: dict[str, torch.Tensor] = {
        "patch_embedding.weight": _resize_rae_patch_embedding_weight(
            state_dict["x_embedder.proj.weight"],
            tuple(model_state["patch_embedding.weight"].shape),
        ),
        "patch_embedding.bias": _resize_tensor_to_shape(
            state_dict["x_embedder.proj.bias"],
            tuple(model_state["patch_embedding.bias"].shape),
        ),
        "time_embedding.0.weight": _resize_tensor_to_shape(
            state_dict["t_embedder.mlp.0.weight"],
            tuple(model_state["time_embedding.0.weight"].shape),
        ),
        "time_embedding.0.bias": _resize_tensor_to_shape(
            state_dict["t_embedder.mlp.0.bias"],
            tuple(model_state["time_embedding.0.bias"].shape),
        ),
        "time_embedding.2.weight": _resize_tensor_to_shape(
            state_dict["t_embedder.mlp.2.weight"],
            tuple(model_state["time_embedding.2.weight"].shape),
        ),
        "time_embedding.2.bias": _resize_tensor_to_shape(
            state_dict["t_embedder.mlp.2.bias"],
            tuple(model_state["time_embedding.2.bias"].shape),
        ),
        "head.modulation": _resize_rae_head_modulation(
            state_dict["final_layer.adaLN_modulation.1.bias"],
            tuple(model_state["head.modulation"].shape),
        ),
        "head.head.weight": _resize_rae_head_weight(
            state_dict["final_layer.linear.weight"],
            tuple(model_state["head.head.weight"].shape),
            patch_size,
        ),
        "head.head.bias": _resize_rae_head_bias(
            state_dict["final_layer.linear.bias"],
            tuple(model_state["head.head.bias"].shape),
            patch_size,
        ),
    }

    time_proj_w = []
    time_proj_b = []
    num_blocks = len(model.blocks)
    for i in range(num_blocks):
        prefix = f"blocks.{i}"
        required_keys = {
            f"{prefix}.attn.qkv.weight",
            f"{prefix}.attn.qkv.bias",
            f"{prefix}.attn.proj.weight",
            f"{prefix}.attn.proj.bias",
            f"{prefix}.mlp.w12.weight",
            f"{prefix}.mlp.w12.bias",
            f"{prefix}.mlp.w3.weight",
            f"{prefix}.mlp.w3.bias",
            f"{prefix}.adaLN_modulation.1.weight",
            f"{prefix}.adaLN_modulation.1.bias",
        }
        missing = sorted(required_keys - set(state_dict.keys()))
        if missing:
            raise ValueError(f"RAE DiT checkpoint missing required block keys for block {i}: {missing}")

        q_w, k_w, v_w, q_b, k_b, v_b = _split_qkv(
            state_dict[f"{prefix}.attn.qkv.weight"],
            state_dict[f"{prefix}.attn.qkv.bias"],
        )
        if f"{prefix}.self_attn.qkv.weight" in model_state:
            overlay[f"{prefix}.self_attn.qkv.weight"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.attn.qkv.weight"],
                tuple(model_state[f"{prefix}.self_attn.qkv.weight"].shape),
            )
            overlay[f"{prefix}.self_attn.qkv.bias"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.attn.qkv.bias"],
                tuple(model_state[f"{prefix}.self_attn.qkv.bias"].shape),
            )
        else:
            overlay[f"{prefix}.self_attn.q.weight"] = _resize_tensor_to_shape(
                q_w,
                tuple(model_state[f"{prefix}.self_attn.q.weight"].shape),
            )
            overlay[f"{prefix}.self_attn.k.weight"] = _resize_tensor_to_shape(
                k_w,
                tuple(model_state[f"{prefix}.self_attn.k.weight"].shape),
            )
            overlay[f"{prefix}.self_attn.v.weight"] = _resize_tensor_to_shape(
                v_w,
                tuple(model_state[f"{prefix}.self_attn.v.weight"].shape),
            )
            overlay[f"{prefix}.self_attn.q.bias"] = _resize_tensor_to_shape(
                q_b,
                tuple(model_state[f"{prefix}.self_attn.q.bias"].shape),
            )
            overlay[f"{prefix}.self_attn.k.bias"] = _resize_tensor_to_shape(
                k_b,
                tuple(model_state[f"{prefix}.self_attn.k.bias"].shape),
            )
            overlay[f"{prefix}.self_attn.v.bias"] = _resize_tensor_to_shape(
                v_b,
                tuple(model_state[f"{prefix}.self_attn.v.bias"].shape),
            )
        overlay[f"{prefix}.self_attn.o.weight"] = _resize_tensor_to_shape(
            state_dict[f"{prefix}.attn.proj.weight"],
            tuple(model_state[f"{prefix}.self_attn.o.weight"].shape),
        )
        overlay[f"{prefix}.self_attn.o.bias"] = _resize_tensor_to_shape(
            state_dict[f"{prefix}.attn.proj.bias"],
            tuple(model_state[f"{prefix}.self_attn.o.bias"].shape),
        )
        if f"{prefix}.norm1.weight" in model_state:
            overlay[f"{prefix}.norm1.weight"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.norm1.weight"],
                tuple(model_state[f"{prefix}.norm1.weight"].shape),
            )
        if f"{prefix}.norm2.weight" in model_state:
            overlay[f"{prefix}.norm2.weight"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.norm2.weight"],
                tuple(model_state[f"{prefix}.norm2.weight"].shape),
            )
        if f"{prefix}.ffn.w12.weight" in model_state:
            overlay[f"{prefix}.ffn.w12.weight"] = _resize_rae_ffn_in_weight(
                state_dict[f"{prefix}.mlp.w12.weight"],
                tuple(model_state[f"{prefix}.ffn.w12.weight"].shape),
            )
            overlay[f"{prefix}.ffn.w12.bias"] = _resize_rae_ffn_in_bias(
                state_dict[f"{prefix}.mlp.w12.bias"],
                tuple(model_state[f"{prefix}.ffn.w12.bias"].shape),
            )
            overlay[f"{prefix}.ffn.w3.weight"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.mlp.w3.weight"],
                tuple(model_state[f"{prefix}.ffn.w3.weight"].shape),
            )
            overlay[f"{prefix}.ffn.w3.bias"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.mlp.w3.bias"],
                tuple(model_state[f"{prefix}.ffn.w3.bias"].shape),
            )
        else:
            overlay[f"{prefix}.ffn.0.weight"] = _resize_rae_ffn_in_weight(
                state_dict[f"{prefix}.mlp.w12.weight"],
                tuple(model_state[f"{prefix}.ffn.0.weight"].shape),
            )
            overlay[f"{prefix}.ffn.0.bias"] = _resize_rae_ffn_in_bias(
                state_dict[f"{prefix}.mlp.w12.bias"],
                tuple(model_state[f"{prefix}.ffn.0.bias"].shape),
            )
            overlay[f"{prefix}.ffn.2.weight"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.mlp.w3.weight"],
                tuple(model_state[f"{prefix}.ffn.2.weight"].shape),
            )
            overlay[f"{prefix}.ffn.2.bias"] = _resize_tensor_to_shape(
                state_dict[f"{prefix}.mlp.w3.bias"],
                tuple(model_state[f"{prefix}.ffn.2.bias"].shape),
            )
        time_proj_w.append(
            _resize_tensor_to_shape(
                state_dict[f"{prefix}.adaLN_modulation.1.weight"],
                tuple(model_state["time_projection.1.weight"].shape),
            )
        )
        time_proj_b.append(
            _resize_tensor_to_shape(
                state_dict[f"{prefix}.adaLN_modulation.1.bias"],
                tuple(model_state["time_projection.1.bias"].shape),
            )
        )

    if time_proj_w:
        overlay["time_projection.1.weight"] = torch.stack(time_proj_w, dim=0).mean(dim=0)
        overlay["time_projection.1.bias"] = torch.stack(time_proj_b, dim=0).mean(dim=0)
    return overlay


def _overlay_video_dit_from_rae_dit(
    model: WanVideoDiT,
    *,
    rae_dit_path: str,
    policy: str = "io_only",
) -> None:
    state_dict = _load_rae_dit_state_dict(rae_dit_path)
    model_state = model.state_dict()
    init_policy = str(policy or "io_only").strip().lower()

    required_keys = {
        "x_embedder.proj.weight",
        "x_embedder.proj.bias",
        "t_embedder.mlp.0.weight",
        "t_embedder.mlp.0.bias",
        "t_embedder.mlp.2.weight",
        "t_embedder.mlp.2.bias",
        "final_layer.linear.weight",
        "final_layer.linear.bias",
        "final_layer.adaLN_modulation.1.bias",
    }
    missing = sorted(required_keys - set(state_dict.keys()))
    if missing:
        raise ValueError(f"RAE DiT checkpoint missing required keys: {missing}")
    if init_policy == "io_only":
        patch_size = tuple(int(v) for v in model.patch_size)
        overlay = {
            "patch_embedding.weight": _resize_rae_patch_embedding_weight(
                state_dict["x_embedder.proj.weight"],
                tuple(model_state["patch_embedding.weight"].shape),
            ),
            "patch_embedding.bias": _resize_tensor_to_shape(
                state_dict["x_embedder.proj.bias"],
                tuple(model_state["patch_embedding.bias"].shape),
            ),
            "head.head.weight": _resize_rae_head_weight(
                state_dict["final_layer.linear.weight"],
                tuple(model_state["head.head.weight"].shape),
                patch_size,
            ),
            "head.head.bias": _resize_rae_head_bias(
                state_dict["final_layer.linear.bias"],
                tuple(model_state["head.head.bias"].shape),
                patch_size,
            ),
        }
    elif init_policy in {"rae_full", "full"}:
        overlay = _build_rae_full_overlay(model, state_dict)
    else:
        raise ValueError(f"Unsupported video_dit_init_policy: {policy}")

    merged_state = dict(model_state)
    for key, value in overlay.items():
        merged_state[key] = value.to(dtype=model_state[key].dtype)
    model.load_state_dict(merged_state, strict=False)
    logger.info(
        "Overlayed video DiT params from RAE DiT checkpoint %s with policy=%s: %s%s",
        rae_dit_path,
        init_policy,
        sorted(overlay.keys()),
        "..." if len(overlay) > 12 else "",
    )


def _validate_dit_config(dit_config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(dit_config, dict):
        raise ValueError(f"`dit_config` must be a dict, got {type(dit_config)}")

    validated = dict(dit_config)

    signature = inspect.signature(WanVideoDiT.__init__)
    allowed_keys = set()
    required_keys = set()
    for name, param in signature.parameters.items():
        if name == "self":
            continue
        allowed_keys.add(name)
        if param.default is inspect.Signature.empty:
            required_keys.add(name)

    unknown_keys = sorted(set(validated) - allowed_keys)
    if unknown_keys:
        raise ValueError(
            f"Unknown keys in `dit_config`: {unknown_keys}. "
            f"Allowed keys: {sorted(allowed_keys)}"
        )

    missing_keys = sorted(required_keys - set(validated))
    if missing_keys:
        raise ValueError(
            f"Missing required keys in `dit_config`: {missing_keys}. "
            "Please specify all required WanVideoDiT constructor args."
        )

    return validated


def _load_registered_model(
    path,
    model_name: str,
    torch_dtype: torch.dtype,
    device: str,
    model_kwargs_override: dict[str, Any] | None = None,
):
    model_hash = hash_model_file(path)

    matched_config = None
    for config in WAN22_MODEL_REGISTRY:
        if config["model_hash"] == model_hash and config["model_name"] == model_name:
            matched_config = config
            break
    if matched_config is None:
        if model_name == "wan_video_dit":
            model_class = WanVideoDiT
            state_dict_converter = None
            model_kwargs = dict(model_kwargs_override or {})
            if not model_kwargs:
                raise ValueError(
                    f"Cannot load unregistered {model_name} from {path} without explicit `dit_config`."
                )
            logger.info(
                "Loading unregistered %s checkpoint by explicit config. File=%s hash=%s",
                model_name,
                path,
                model_hash,
            )
        elif model_name == "wan_video_text_encoder":
            model_class = WanTextEncoder
            state_dict_converter = None
            model_kwargs = dict(model_kwargs_override or {})
            logger.info(
                "Loading unregistered %s checkpoint with default constructor. File=%s hash=%s",
                model_name,
                path,
                model_hash,
            )
        else:
            raise ValueError(
                f"Cannot detect model type for {model_name}. File: {path}. "
                f"Model hash: {model_hash}. This standalone package follows DiffSynth hash-based loading."
            )
    else:
        model_class = matched_config["model_class"]
        model_kwargs = dict(matched_config.get("extra_kwargs", {}))
        if model_kwargs_override is not None:
            model_kwargs.update(model_kwargs_override)
        state_dict_converter = matched_config.get("state_dict_converter")

    model = model_class(**model_kwargs)
    state_dict = load_state_dict(path, torch_dtype=torch_dtype, device="cpu")
    if state_dict_converter is not None:
        state_dict = state_dict_converter(state_dict)
    _load_state_dict_with_resize(model, state_dict, model_name=model_name)
    model = model.to(device=device, dtype=torch_dtype)
    return model


def _resolve_configs(
    model_id: str,
    tokenizer_model_id: str,
    redirect_common_files: bool = True,
    vae_origin_file_pattern: str = "Wan2.2_VAE.pth",
):
    dit_config = ModelConfig(model_id=model_id, origin_file_pattern="diffusion_pytorch_model*.safetensors")
    text_config = ModelConfig(model_id=model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth")
    vae_config = ModelConfig(model_id=model_id, origin_file_pattern=vae_origin_file_pattern)
    tokenizer_config = ModelConfig(model_id=tokenizer_model_id, origin_file_pattern="google/umt5-xxl/")

    if redirect_common_files:
        redirect_dict = {
            "models_t5_umt5-xxl-enc-bf16.pth": ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors"),
            "Wan2.2_VAE.pth": ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "Wan2.2_VAE.safetensors"),
            "Wan2.1_VAE.pth": ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "Wan2.1_VAE.safetensors"),
        }
        text_config.model_id, text_config.origin_file_pattern = redirect_dict[text_config.origin_file_pattern]
        if vae_config.origin_file_pattern in redirect_dict:
            vae_config.model_id, vae_config.origin_file_pattern = redirect_dict[vae_config.origin_file_pattern]
    return dit_config, text_config, vae_config, tokenizer_config


def load_wan22_ti2v_5b_components(
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
    model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
    tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
    tokenizer_max_len: int = 512,
    redirect_common_files: bool = True,
    dit_config: dict[str, Any] | None = None,
    skip_dit_load_from_pretrain: bool = False,
    load_text_encoder: bool = True,
    autoencoder_type: str = "wan_vae",
    autoencoder_config: dict[str, Any] | None = None,
    video_dit_rae_init_path: str | None = None,
    video_dit_init_policy: str | None = None,
    load_autoencoder: bool = True,
):
    logger.info("Loading Wan video components...")
    start = time.time()

    if dit_config is None:
        raise ValueError("`dit_config` is required for Wan component loading.")
    validated_dit_config = _validate_dit_config(dit_config)

    autoencoder_key = str(autoencoder_type).strip().lower()
    if autoencoder_key not in {"wan_vae", "rae"}:
        raise ValueError(f"Unsupported `autoencoder_type`: {autoencoder_type}")
    if autoencoder_config is None:
        autoencoder_config = {}

    vae_origin_file_pattern = str(autoencoder_config.get("checkpoint_name", "Wan2.2_VAE.pth"))
    dit_model_config, text_config, vae_config, tokenizer_config = _resolve_configs(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=redirect_common_files,
        vae_origin_file_pattern=vae_origin_file_pattern,
    )

    if load_text_encoder:
        text_config.download_if_necessary()
        tokenizer_config.download_if_necessary()
    if load_autoencoder and autoencoder_key == "wan_vae":
        vae_config.download_if_necessary()

    init_policy = str(video_dit_init_policy or "io_only")
    if skip_dit_load_from_pretrain:
        logger.info(
            "Skipping pretrained video DiT load (`skip_dit_load_from_pretrain=True`); "
            "initializing video expert randomly and expecting checkpoint override."
        )
        dit: WanVideoDiT = WanVideoDiT(**validated_dit_config).to(device=device, dtype=torch_dtype)
        if video_dit_rae_init_path is not None:
            _overlay_video_dit_from_rae_dit(
                dit,
                rae_dit_path=str(video_dit_rae_init_path),
                policy=init_policy,
            )
        dit_path = SKIPPED_PRETRAIN_SENTINEL
    else:
        dit_model_config.download_if_necessary()
        dit = _load_registered_model(
            dit_model_config.path,
            "wan_video_dit",
            torch_dtype=torch_dtype,
            device=device,
            model_kwargs_override=validated_dit_config,
        )
        if video_dit_rae_init_path is not None:
            _overlay_video_dit_from_rae_dit(
                dit,
                rae_dit_path=str(video_dit_rae_init_path),
                policy=init_policy,
            )
        dit_path = str(dit_model_config.path)
    text_encoder: WanTextEncoder | None = None
    tokenizer: HuggingfaceTokenizer | None = None
    text_encoder_path: str | None = None
    tokenizer_path: str | None = None
    if load_text_encoder:
        text_encoder = _load_registered_model(
            text_config.path,
            "wan_video_text_encoder",
            torch_dtype=torch_dtype,
            device=device,
        )
        tokenizer = HuggingfaceTokenizer(
            name=tokenizer_config.path,
            seq_len=int(tokenizer_max_len),
            clean="whitespace",
        )
        text_encoder_path = str(text_config.path)
        tokenizer_path = str(tokenizer_config.path)
    else:
        logger.info(
            "Skipping pretrained text encoder/tokenizer load (`load_text_encoder=False`); "
            "training must provide cached `context/context_mask`."
        )
    if load_autoencoder:
        if autoencoder_key == "wan_vae":
            vae: torch.nn.Module = _load_registered_model(
                vae_config.path,
                "wan_video_vae",
                torch_dtype=torch_dtype,
                device=device,
            )
            vae_path = str(vae_config.path)
        else:
            vae = RAEVideoAutoencoder(**autoencoder_config).to(device=device, dtype=torch_dtype)
            vae_path = str(Path(vae.repo_path).resolve())
    else:
        vae = torch.nn.Identity()
        vae_path = SKIPPED_PRETRAIN_SENTINEL

    logger.info("Finished loading Wan video components in %.2f seconds.", time.time() - start)
    return Wan22LoadedComponents(
        dit=dit,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        dit_path=dit_path,
        vae_path=vae_path,
        text_encoder_path=text_encoder_path,
        tokenizer_path=tokenizer_path,
    )
