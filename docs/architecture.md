# Architecture

This document is the contract between the HuggingFace reference (`reference/modeling_hymba.py`) and the MLX port (`src/mlx_hymba/`). Every shape, dtype, parameter name and dataflow decision lives here. Read it before touching any code in `src/mlx_hymba/layers/`.

Line numbers below refer to `reference/modeling_hymba.py` (NVIDIA's vendored implementation).

## Reference snapshot — `nvidia/Hymba-1.5B-Instruct`

### Hyperparameters

| Field | Value | Notes |
|---|---|---|
| `hidden_size` | 1600 | model embedding dim |
| `intermediate_size` | 5504 | FFN inner dim |
| `num_hidden_layers` | 32 | all hybrid (`layer_type = "h" * 32`) |
| `num_attention_heads` | 25 | |
| `num_key_value_heads` | 5 | GQA, ratio 5:1 |
| `v_head_dim` | 128 | derived: `intermediate_size / num_attention_heads` (5504 / 25 ≈ 220, rounded) |
| `vocab_size` | 32001 | LLaMA tokenizer + 1 extra |
| `tie_word_embeddings` | true | `lm_head` shares weights with `embed_tokens` |
| `max_position_embeddings` | 8192 | NTK RoPE scales from `orig_max_position_embeddings=2048` |
| `rope_theta` / `rope_type` | 10000.0 / `"ntk"` | NTK-aware rotary scaling |
| `global_attn_idx` | `[0, 15, 31]` | layers using **full** attention (3 of 32) |
| `sliding_window` | 1024 | window size for the other 29 layers |
| `num_memory_tokens` | 128 | learnable tokens prepended to every sequence |
| `memory_tokens_interspersed_every` | 0 | so memory tokens are only at the start, not periodically |
| `kv_reuse_group` | 14 groups (see below) | layers that share K/V projections |
| `mamba_d_state` | 16 | SSM state dim |
| `mamba_d_conv` | 4 | conv kernel size in the Mamba branch |
| `mamba_expand` | 2 | so `intermediate_size_mamba = 2 * 1600 = 3200` |
| `mamba_dt_rank` | 100 | rank of the discrete-time projection |
| `num_mamba` | 1 | one Mamba head per layer, parallel to attention |
| `num_experts` | 1 | no MoE in the 1.5B; field reserved for future variants |
| `rms_norm_eps` | 1e-6 | |

### `kv_reuse_group` (14 pairs / triples)

Layers where the first index is the **producer** (computes K/V), the rest are **consumers** (reuse them).

```
[ [1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14],
  [16, 17, 18], [19, 20], [21, 22], [23, 24], [25, 26], [27, 28], [29, 30] ]
```

Consumer layers (`reuse_kv=True`) do **not** instantiate `k_proj` / `v_proj` and instead receive `kv_last_layer` from the loop in `HymbaModel.forward`.

### Top-level class inventory

| Class | Line | Role in port |
|---|---|---|
| `HymbaRMSNorm`, `PerheadHymbaRMSNorm`, `HymbaOnlyNorm` | 172 / 189 / 214 | Normalization variants. Map to `mlx.nn.RMSNorm` for the basic case. |
| `LlamaRotaryEmbedding` | 231 | RoPE. Hymba uses the `ntk` flavour — see RoPE notes below. |
| `HybridMambaAttentionDynamicCache` | 365 | Custom cache (attention KV + Mamba conv/ssm state). Risky piece of Phase 5. |
| `HymbaAttention` | 476 | Base attention; we implement this once in MLX. |
| `HymbaFlashAttention2`, `HymbaSdpaAttention`, `HymbaFlexAttention` | 587 / 1058 / 1179 | PyTorch backend variants — we only need one MLX version. |
| **`HymbaBlock`** | **1471** | **Novel piece**: parallel attention + Mamba in the same layer. |
| `HymbaMLP` | 1738 | Standard SwiGLU MLP — reusable from `mlx-lm`. |
| `HymbaSparseMoeBlock` | 1763 | MoE — **skip** for 1.5B (`num_experts=1`). |
| `HymbaDecoderLayer` | 1858 | One decoder layer; wires `HymbaBlock` + MLP + norms + residuals. |
| `HymbaModel` | 2077 | Top-level: embeddings + memory-token prepend + layer loop + KV-reuse routing. |
| `HymbaForCausalLM` | 2417 | LM head wrapper on top of `HymbaModel`. |

---

## Top-down forward pass

This is the data flow we have to reproduce in MLX.

```
input_ids: (B, T)
   │
   ▼
embed_tokens                                 → (B, T, H)            [H=1600]
   │
   ▼
prepend memory_tokens (first pass only)      → (B, M + T, H)       [M=128]
   │
   ▼
build attention_mask (4D causal)
build attention_mask_swa (sliding window, w=1024)
   │
   ▼
for layer_idx in 0..31:                              ──┐
   input_layernorm                                    │
   HymbaBlock (mamba) ───┬── attention branch (Q,K,V) │
                         └── Mamba branch (conv+SSM)  │   per-layer
                         fuse: (norm(attn) + norm(scan)) / 2
                         out_proj                     │
   residual + h          ────────────────────────────►│
   pre_moe_layernorm                                  │
   HymbaMLP (SwiGLU)                                  │
   residual + h          ────────────────────────────►│
                                                      │
   ── if i is a "producer" in kv_reuse_group: ────────┘
       publish (K, V) to a dict; next layer in the
       group's "consumer" list reads it via kv_last_layer
   │
   ▼
final_layernorm                              → (B, M + T, H)
   │
   ▼
drop the M memory-token outputs              → (B, T, H)
   │
   ▼
lm_head (tied with embed_tokens)             → (B, T, vocab_size)
```

References: `HymbaModel.forward` lines 2153–2411, `HymbaDecoderLayer.forward` lines 1879–1955.

---

## HymbaBlock deep dive (the novel piece)

`HymbaBlock` (lines 1471–1734) is the single block worth designing carefully. It runs attention and Mamba **in parallel within the same layer** and fuses their outputs.

### Initialization

```python
self.intermediate_size      = mamba_expand * hidden_size           # 2 * 1600 = 3200
self.attn_hidden_size       = hidden_size                          # 1600
self.k_hidden_size          = (5/25) * attn_hidden_size            # = 320
self.v_hidden_size          = (5/25) * attn_hidden_size * 2        # = 640

if reuse_kv:
    latent_dim = intermediate_size + attn_hidden_size              # 3200 + 1600 = 4800  (Q only)
else:
    latent_dim = intermediate_size + attn_hidden_size + k_hidden_size + v_hidden_size
                                                                    # 3200 + 1600 + 320 + 640 = 5760

in_proj     :  Linear(hidden_size, latent_dim + intermediate_size)  # outputs split into Q[K,V] + mamba + gate
out_proj    :  Linear(intermediate_size, hidden_size)               # 3200 → 1600
conv1d      :  Conv1d(intermediate_size, intermediate_size, kernel=4, groups=intermediate_size)  # depthwise
x_proj      :  Linear(intermediate_size, dt_rank + 2*ssm_state_size)   # 3200 → 100 + 16 + 16 = 132
dt_proj     :  Linear(dt_rank, intermediate_size)                      # 100 → 3200
A_log       :  Parameter (intermediate_size, ssm_state_size)           # 3200 × 16
D           :  Parameter (intermediate_size,)                          # 3200
self_attn   :  HymbaAttention(..., attn_only_wo_proj=True)             # no q/k/v_proj inside
pre_avg_layernorm1, pre_avg_layernorm2 : HymbaRMSNorm(intermediate_size)
dt_layernorm:  HymbaRMSNorm(dt_rank)
B_layernorm:   HymbaRMSNorm(ssm_state_size)
C_layernorm:   HymbaRMSNorm(ssm_state_size)
```

The `self_attn` instance has **`attn_only_wo_proj=True`** which means it does NOT instantiate its own `q_proj/k_proj/v_proj` — those projections happen in `HymbaBlock.in_proj` and the resulting tensors are passed in.

### Forward (`cuda_kernels_forward`, lines 1579–1710)

```
hidden_states: (B, T, H)
   │
   ▼
in_proj                            → (B, latent_dim + I, T)        [I = intermediate_size = 3200]
   │
   ▼
split:                              hidden_part: (B, latent_dim, T)
                                    gate:        (B, I, T)
   │
   ▼
split hidden_part:
   if reuse_kv:                     query_states:  (B, I_attn, T)        [I_attn = attn_hidden_size = 1600]
                                    mamba_states:  (B, I, T)
   else:                            query_states:  (B, I_attn, T)
                                    key_states:    (B, I_k, T)            [I_k = k_hidden_size = 320]
                                    value_states:  (B, I_v, T)            [I_v = v_hidden_size = 640]
                                    mamba_states:  (B, I, T)
   │
   ├──── ATTENTION BRANCH ─────────────────────────────────────────┐
   │  conv1d (depthwise causal) on mamba_states                    │
   │  self_attn(Q, K, V, kv_last_layer if reuse_kv else None)      │
   │   → attn_outputs: (B, T, I)                                   │
   │   → attn_key_value: (K, V) emitted only by non-reuse layers   │
   │                                                                │
   ├──── MAMBA BRANCH ──────────────────────────────────────────────┤
   │  x_proj(mamba_states.T)         → (B, T, dt_rank + 2*N)        │
   │   split → dt: (B,T,dt_rank), B_mat: (B,T,N), C_mat: (B,T,N)    │
   │  dt_layernorm(dt), B_layernorm(B_mat), C_layernorm(C_mat)     │
   │  dt_proj(dt)                    → (B, I, T)                    │
   │  A = -exp(A_log.float())                                       │
   │  selective_scan_fn(                                            │
   │    u=mamba_states, delta=dt, A=A, B=B_mat.T, C=C_mat.T,        │
   │    D=D, z=gate, delta_bias=dt_proj.bias, delta_softplus=True   │
   │  )                              → scan_outputs: (B, I, T)      │
   │                                                                │
   ├──── FUSE ──────────────────────────────────────────────────────┤
   │  (pre_avg_layernorm1(attn_outputs)                             │
   │ + pre_avg_layernorm2(scan_outputs.T))                          │
   │ / 2                             → fused: (B, T, I)             │
   └────────────────────────────────────────────────────────────────┘
   │
   ▼
out_proj                            → (B, T, H)
```

Key observations:

1. **Both branches share `mamba_states`** — what enters the conv+SSM is the same projected tensor space as the K/V (when present). The `in_proj` produces everything in one linear; the split is positional.
2. **`gate` is consumed inside the Mamba scan** as the `z` argument of `selective_scan_fn`. It's not used by attention.
3. **Two layernorms before averaging** mean attention and Mamba outputs are *each* normalized first, then averaged. This is what stabilises mixing two outputs that come from very different operators.
4. **`reuse_kv` only skips K/V projection** — Q is always computed locally. The consumer layer receives K/V via the `kv_last_layer` argument and passes it to `self_attn`.

### Incremental decode (cache hit, `use_precomputed_states = True`)

When generating with `use_cache=True`, after the first call each layer takes `seq_len=1`. In that case:

- `causal_conv1d_update` updates the conv state buffer in-place and returns the new step.
- `selective_state_update` advances the SSM state by one step (closed-form, O(1)).
- Self-attention runs with `past_key_value` to extend the K/V cache.

This is the path Phase 5 needs to wire up; the prefill path above is what Phase 4 (parity) validates.

---

## HymbaDecoderLayer (line 1858)

```
input_layernorm(h) → HymbaBlock (mamba) → + residual
pre_moe_layernorm(h) → HymbaMLP (SwiGLU) → + residual
```

Standard pre-norm residual structure with two residual stages per layer. `HymbaSparseMoeBlock` collapses to a single `HymbaMLP` when `num_experts == 1` (the case here).

---

## Memory tokens flow

NVIDIA's implementation handles memory tokens **at the model level**, not per-layer:

1. **Prepend** at the start of `HymbaModel.forward` (lines 2219–2238):
   ```
   inputs_embeds : (B, T, H)
   mem = repeat(memory_tokens, 'n d -> b n d', b=B)  # (B, 128, H)
   inputs_embeds = concat(mem, inputs_embeds, dim=1)  # (B, 128 + T, H)
   position_ids = arange(128 + T)
   ```
2. **All decoder layers see** the extended sequence of `(B, 128 + T, H)`.
3. **Strip at the end** (lines 2381–2390):
   ```
   hidden_states = hidden_states[:, 128:]  # drop the memory outputs
   ```
4. Only the **first** forward pass prepends (subsequent decode steps don't — the memory tokens are already in the KV cache).

This means **MLX implementation only touches memory tokens in the top-level model**, not in `HymbaBlock`.

---

## Cross-layer KV sharing flow

Implemented in `HymbaModel.forward` (lines 2310–2371):

```python
shared_kv_cache_dict = {}        # group_id -> (K, V)
kv_last_layer = None

for i, decoder_layer in enumerate(self.layers):
    # If this layer is a consumer, fetch (K, V) from its producer
    for group_id, item in enumerate(self.kv_reuse_group):
        if i in item['consumer']:
            kv_last_layer = shared_kv_cache_dict[group_id]
            break
    else:
        kv_last_layer = None

    layer_outputs = decoder_layer(..., kv_last_layer=kv_last_layer if reuse else None)

    # If this layer is a producer, publish its (K, V) for the consumer(s)
    for group_id, item in enumerate(self.kv_reuse_group):
        if i == item['producer']:
            shared_kv_cache_dict[group_id] = layer_outputs[-1]
            break
```

The producer's `HymbaBlock.self_attn.forward()` returns `(K, V)` after RoPE has been applied; the consumer's layer passes that same `(K, V)` to its own `self_attn`, skipping projection.

**Implication for the MLX port**: the layer loop in `HymbaModel` needs the same routing dict, and `HymbaBlock` needs to accept an optional `kv_last_layer` argument.

---

## Cache structure (`HybridMambaAttentionDynamicCache`, line 365)

Per-layer state lists with one entry per layer:

| Field | Shape | Purpose |
|---|---|---|
| `key_cache[i]` | `(B, n_heads_kv, T_cached, head_dim)` | attention K cache (only at "producer" layers) |
| `value_cache[i]` | `(B, n_heads_kv, T_cached, head_dim)` | attention V cache |
| `conv_states[i]` | `(B, intermediate_size, conv_kernel)` | Mamba conv1d state |
| `ssm_states[i]` | `(B, intermediate_size, ssm_state_size)` | Mamba SSM state |
| `mamba_past_length[i]` | int | how many tokens the Mamba branch has seen |

Plus scalars: `dtype`, `has_previous_state`, `layer_type`.

Note: `HybridMambaAttentionDynamicCache.__init__` does **not** call `super().__init__()` — it skips the parent `DynamicCache` setup. In `transformers >= 4.45`, the parent introduced new attributes (`self.layers`, `seen_tokens` semantics, `get_max_length` removal) that this cache doesn't honor. Phase 5 has to either supply those via monkey-patches (what `scripts/00_baseline_hf.py` does today) or reimplement the cache cleanly in MLX.

---

## Parameter map (HF → MLX)

Per layer (with `i` the layer index, branching on whether `i` is a reuse-consumer):

| HF parameter name | MLX parameter name (proposed) | Shape | Notes |
|---|---|---|---|
| `model.embed_tokens.weight` | `embed_tokens.weight` | (vocab, H) | tied with `lm_head.weight` |
| `model.memory_tokens` | `memory_tokens` | (128, H) | learnable prefix |
| `model.final_layernorm.weight` | `final_layernorm.weight` | (H,) | RMSNorm |
| `model.layers.i.input_layernorm.weight` | `layers.i.input_layernorm.weight` | (H,) | |
| `model.layers.i.pre_moe_layernorm.weight` | `layers.i.pre_moe_layernorm.weight` | (H,) | |
| `model.layers.i.mamba.in_proj.weight` | `layers.i.block.in_proj.weight` | (latent + I, H) | latent depends on reuse |
| `model.layers.i.mamba.out_proj.weight` | `layers.i.block.out_proj.weight` | (H, I) | |
| `model.layers.i.mamba.conv1d.weight` | `layers.i.block.conv1d.weight` | (I, 1, conv_k) | depthwise |
| `model.layers.i.mamba.conv1d.bias` | `layers.i.block.conv1d.bias` | (I,) | |
| `model.layers.i.mamba.x_proj.0.weight` | `layers.i.block.x_proj.weight` | (dt_rank + 2*N, I) | unwrap ModuleList[0] |
| `model.layers.i.mamba.dt_proj.0.weight` | `layers.i.block.dt_proj.weight` | (I, dt_rank) | |
| `model.layers.i.mamba.dt_proj.0.bias` | `layers.i.block.dt_proj.bias` | (I,) | |
| `model.layers.i.mamba.A_log.0` | `layers.i.block.A_log` | (I, N) | |
| `model.layers.i.mamba.D.0` | `layers.i.block.D` | (I,) | |
| `model.layers.i.mamba.pre_avg_layernorm1.weight` | `layers.i.block.attn_norm.weight` | (I,) | rename for clarity |
| `model.layers.i.mamba.pre_avg_layernorm2.weight` | `layers.i.block.mamba_norm.weight` | (I,) | rename for clarity |
| `model.layers.i.mamba.dt_layernorm.weight` | `layers.i.block.dt_norm.weight` | (dt_rank,) | |
| `model.layers.i.mamba.B_layernorm.weight` | `layers.i.block.B_norm.weight` | (N,) | |
| `model.layers.i.mamba.C_layernorm.weight` | `layers.i.block.C_norm.weight` | (N,) | |
| `model.layers.i.moe.experts.0.gate_proj.weight` | `layers.i.mlp.gate_proj.weight` | (FFN, H) | num_experts=1, unwrap |
| `model.layers.i.moe.experts.0.up_proj.weight` | `layers.i.mlp.up_proj.weight` | (FFN, H) | |
| `model.layers.i.moe.experts.0.down_proj.weight` | `layers.i.mlp.down_proj.weight` | (H, FFN) | |
| `model.layers.i.moe.router.weight` | (skip) | (1, H) | trivial when 1 expert |

Where:
- `H` = `hidden_size` = 1600
- `I` = `intermediate_size` (Mamba) = `mamba_expand * H` = 3200
- `FFN` = `intermediate_size` (MLP, separate config field) = 5504
- `N` = `mamba_d_state` = 16
- `dt_rank` = `mamba_dt_rank` = 100
- `conv_k` = `mamba_d_conv` = 4

Phase 3 (`src/mlx_hymba/convert.py`) implements this mapping.

---

## Reusable primitives from `mlx-lm`

What we pull from the existing `mlx-lm` package without rewriting:

- **`mlx_lm.models.mamba`** — `mamba_block` / `MambaBlock` skeleton, especially the slow path of `selective_scan` (we can wrap or copy this for the Mamba branch).
- **`mlx_lm.models.rope_utils.initialize_rope`** — handles all RoPE variants including NTK scaling.
- **`mlx_lm.models.base.scaled_dot_product_attention`** — standard SDPA with optional sliding-window.
- **`mlx_lm.models.base.create_attention_mask`** — builds the causal mask + optional sliding window.
- **`mlx.nn.RMSNorm`** — `mlx-lm` does not need a custom norm; the stock one works.
- **`mlx_lm.models.cache`** — `KVCache` and `RotatingKVCache` for the attention side. We'll need a custom `MambaCache` (state-space side) and combine into the equivalent of `HybridMambaAttentionDynamicCache`.

## What we have to write fresh

- **Parallel hybrid head fusion**: the dual layernorm + average operation (`(norm1(attn) + norm2(scan)) / 2`).
- **`HymbaBlock.in_proj` splitting**: the projection then partition into Q/[K/V]/Mamba/gate.
- **Cross-layer KV sharing routing**: in the top-level `HymbaModel.forward`.
- **Memory-token prepend / strip** at the model boundaries.
- **Combined cache** holding attention KV + Mamba conv state + SSM state per layer.
- **`mlx-lm` integration shim** (`integrations/mlx_lm.py`) that registers `hymba` as a known `model_type` so `mlx_lm.load(...)` resolves to our model.

## Open design questions (Phase 1.5)

These are decisions we'll lock as we start Phase 2:

1. **Cache as a class hierarchy or composition?** A clean MLX implementation would have `HybridCache` *compose* an `AttentionCache` and a `MambaCache`, rather than mimic the messy diamond from PyTorch.
2. **Memory tokens as model parameter or as a separate `nn.Module`?** A separate module makes saving / loading cleaner; a bare parameter matches HF more directly.
3. **NTK RoPE math**: confirm `mlx_lm.models.rope_utils.initialize_rope` produces the same `inv_freq` as Hymba's `_init_rope` with `rope_type="ntk"`, given the same `max_position_embeddings` / `orig_max_position_embeddings`.
4. **K/V sharing via passing tensors vs storing in cache**: NVIDIA passes `kv_last_layer` as a per-step Python variable. We could instead have the cache itself be aware of sharing groups and have layer N pull from layer M directly. Decide before Phase 5.

Resolutions go into a follow-up `decisions.md`.
