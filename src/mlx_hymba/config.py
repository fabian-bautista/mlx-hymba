"""Hymba configuration dataclass.

Field names and defaults match `nvidia/Hymba-1.5B-Instruct/config.json` so
that ``HymbaConfig.from_dict(json.load(open("config.json")))`` is a no-op
mapping. Fields we know the MLX port does *not* need (training-only,
deprecated, or reserved) are intentionally omitted; `from_dict` silently
ignores unknown keys so adding them later is a non-breaking change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HymbaConfig:
    """Hymba model configuration."""

    # --- model identity ---
    model_type: str = "hymba"
    vocab_size: int = 32001
    tie_word_embeddings: bool = True

    # --- core dims ---
    hidden_size: int = 1600
    intermediate_size: int = 5504
    num_hidden_layers: int = 32
    num_attention_heads: int = 25
    num_key_value_heads: int = 5            # GQA: 25 Q heads share 5 KV heads (5:1)
    v_head_dim: int = 128
    kq_head_dim: int = -1                   # -1 means "derived from hidden_size / num_attention_heads"
    attn_hidden_size: int = -1              # -1 means "= hidden_size"

    # --- positional encoding ---
    max_position_embeddings: int = 8192
    orig_max_position_embeddings: int = 2048
    rope: bool = True
    rope_theta: float = 10000.0
    rope_type: str = "ntk"

    # --- attention pattern (Hymba-specific) ---
    # Indices of layers that use **global** attention. All others use the
    # local sliding-window variant below.
    global_attn_idx: list[int] = field(default_factory=lambda: [0, 15, 31])
    sliding_window: int = 1024

    # --- layer composition ---
    # "h" means a hybrid layer (parallel attention + Mamba). Length must
    # equal num_hidden_layers.
    layer_type: list[str] = field(default_factory=lambda: ["h"] * 32)

    # --- cross-layer KV sharing (Hymba-specific) ---
    # Each inner list is a group of layer indices that share K/V projections;
    # the first index in the group is the "owner" and the rest reuse it.
    kv_reuse_group: list[list[int]] = field(default_factory=list)
    kv_reuse_every_i_layer: int = -1        # -1 means "use kv_reuse_group instead"
    kv_weight_reuse: bool = False

    # --- Mamba SSM (Hymba-specific) ---
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2
    mamba_dt_rank: int = 100
    mamba_conv_bias: bool = True
    mamba_proj_bias: bool = False
    mamba_inner_layernorms: bool = True
    use_mamba_kernels: bool = True
    num_mamba: int = 1                      # number of Mamba heads per layer
    # Maps layer index (as string in HF) to per-layer Mamba conv dim. Loaded
    # lazily as needed; default keeps it None so unset configs stay light.
    conv_dim: Optional[dict[str, int]] = None

    # --- meta / memory tokens ---
    num_memory_tokens: int = 128
    memory_tokens_interspersed_every: int = 0

    # --- normalization / activation ---
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    mlp_hidden_act: str = "silu"
    kq_norm: str = "none"
    initializer_range: float = 0.02

    # --- attention dropout (inference-time = 0) ---
    attention_dropout: float = 0.0

    # --- MoE (set to 1 for the 1.5B; reserved for future MoE Hymba variants) ---
    num_experts: int = 1
    num_experts_per_tok: int = 1
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001

    # --- engine knobs ---
    calc_logits_for_entire_prompt: bool = False
    use_cache: bool = False

    # --- tokenizer hints ---
    bos_token_id: Optional[int] = 1
    eos_token_id: Optional[int] = 2
    pad_token_id: Optional[int] = 0

    @classmethod
    def from_dict(cls, d: dict) -> "HymbaConfig":
        """Build a HymbaConfig from a HuggingFace config.json dict.

        Unknown keys are silently ignored so future HF additions do not
        break loading.
        """
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})
