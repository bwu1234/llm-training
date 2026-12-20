# Qwen3-0.6B base model

`llm_training.model.qwen3` is a modular port of `reasoning_from_scratch/qwen3.py` from
Sebastian Raschka's *Build a Reasoning Model (From Scratch)*. It loads the released
Qwen3-0.6B base weights as the starting point for fine-tuning. It sits beside the GPT-2
modules in `model/gpt2/` ([GPT-2 guide](gpt2.md)); each family keeps its architecture, weights, and tokenizer in its own
package.

**Status:** the architecture, pinned weight loading, and tokenizer are in place and checked
against Hugging Face Transformers. Two ways to fine-tune it exist: GRPO on MATH, with its own
commands ([GRPO guide](grpo.md)), and the next-token `train` command with `model.arch: qwen3`
and `model.init_from: qwen3-0.6b-base`, for continued pretraining on `uint32` token files or
supervised fine-tuning ([fine-tuning guide](finetuning.md)). `predict` and `generate` load
either family. Training Qwen3 from random weights is not built ([backlog](backlog.md)).

## Usage

```python
from llm_training.model.qwen3.pretrained import load_qwen3_base, prepare_qwen3_base

prepare_qwen3_base("data/qwen3-0.6b-base")  # the only network step; ~1.5 GB, skips verified files
model, tokenizer = load_qwen3_base("data/qwen3-0.6b-base", device="mps", attn_impl="sdpa")
```

`load_qwen3_base` accepts any directory that holds the two pinned files, including an existing
`reasoning-from-scratch/qwen3` download. It checks both SHA-256 hashes before loading. The
weights are stored in bfloat16 and widen exactly into the float32 model. On an M2 Max (MPS),
loading takes about 4 s.

## How it differs from the GPT model

Both models share one interface: `forward(token_ids) -> [batch, seq, vocab]` logits. Every
component is different:

| | GPT (`model/gpt2/`) | Qwen3 (`model/qwen3/`) |
| --- | --- | --- |
| Positions | learned table added to embeddings | RoPE on queries and keys, θ = 1,000,000 |
| Normalization | LayerNorm (scale + shift) | RMSNorm (scale only), also on Q and K per head |
| Attention | multi-head, `head_dim = emb_dim / n_heads` | grouped-query: 16 query heads share 8 K/V heads; `head_dim` 128 set independently |
| Feed-forward | GELU, width 4 × `emb_dim` | SwiGLU, `silu(fc1(x)) * fc2(x)`, width 3072 |
| Biases, dropout | configurable | none |
| Output head | optionally tied | tied to the token embedding |

The fields each family's recipe accepts, and why GPT-2 has some Qwen3 lacks, are in
[Model configuration](reference/model-config.md).

The preset `QWEN3_0_6B` has 596,049,920 parameters: 28 layers, `emb_dim` 1024, and a
151,936-token vocabulary. The fine-tuning recipes untie the output head, as the book's
chapters 6 and 8 do, which adds a second 151,936 × 1,024 matrix: 751,632,384 parameters.
The [architecture explorer](https://bwu1234.github.io/llm-training/) ([local copy](architecture/index.html)) shows both side by side with GPT-2.

## Data flow

The outline matches GPT's: embed the tokens, run the blocks, normalize, project to the
vocabulary. Shapes below are for the 0.6B preset; `B` is the batch size and `T` the number of
tokens.

1. **Token embedding.** Each token ID becomes a 1,024-wide vector. There is no position
   table and no dropout: position enters inside attention, through RoPE.
2. **Shared inputs for every block.** The forward pass builds one causal mask, a `[T, T]`
   boolean that is true above the diagonal. Every block receives it, together with the RoPE
   tables `cos` and `sin`. Those are `[context_length, head_dim]` buffers computed once,
   when the model is built.
3. **28 transformer blocks**, the same structure with separate weights.
4. **Final RMSNorm and vocabulary projection** to 151,936 logits per position. The released
   model ties the projection to the token embedding.

```mermaid
flowchart TD
    A["Token IDs [B, T]"] --> B["Look up each ID's row in the embedding table (151,936 × 1,024): [B, T, 1,024]"]
    B --> F["Transformer blocks: 28"]
    M["Causal mask, built once per forward pass"] --> F
    R["RoPE tables cos and sin: 40,960 × 128, built with the model"] --> F
    F --> G["Final RMSNorm"]
    G --> H["Vocabulary projection: 1,024 to 151,936, tied to the embedding table"]
    H --> I["Next-token logits [B, T, 151,936]"]
```

Each block is pre-normalized, like GPT-2's, with a residual connection around each of its two
sublayers. The feed-forward sublayer is SwiGLU: two parallel projections up to 3,072. One
passes through SiLU and gates the other by element-wise multiplication, then `fc3` projects
back. No sublayer has dropout or biases.

```mermaid
flowchart TD
    X["Input x [B, T, 1,024]"] --> N1["RMSNorm"]
    N1 --> A["Grouped-query attention, given the mask and RoPE tables"]
    X --> R1["Add residual"]
    A --> R1
    R1 --> N2["RMSNorm"]
    N2 --> F1["fc1: 1,024 to 3,072"]
    N2 --> F2["fc2: 1,024 to 3,072"]
    F1 --> S["SiLU"]
    S --> MUL["Multiply element-wise"]
    F2 --> MUL
    MUL --> F3["fc3: 3,072 to 1,024"]
    R1 --> R2["Add residual"]
    F3 --> R2
    R2 --> Y["Output [B, T, 1,024]"]
```

Inside attention, queries get 16 heads but keys and values only 8, each 128 wide.

- **QK-norm.** After the split into heads, queries and keys are RMS-normalized per head, over
  their 128 channels.
- **RoPE.** Then both are rotated by position. `compute_rope_params` gives position `m` and
  channel pair `i` the angle `m · θ^(−2i/128)`, with θ = 1,000,000. `apply_rope` uses the
  split-halves layout, the same as Hugging Face Transformers: it rotates channel `i` together
  with channel `i + 64`, computing `x · cos + (−x₂, x₁) · sin`. Rotating a query at position
  `m` and a key at position `n` this way makes their dot product depend only on `m − n`.
- **Sharing K and V.** `repeat_interleave` then copies each key and value head for the 2
  query heads it serves, and attention proceeds as in GPT-2.
- **Width.** The joined heads are 2,048 wide, wider than the 1,024-wide residual stream, so
  `out_proj` maps them back down.

```mermaid
flowchart TD
    X["Normalized input [B, T, 1,024]"] --> Q["W_query: to 16 heads × 128"]
    X --> K["W_key: to 8 heads × 128"]
    X --> V["W_value: to 8 heads × 128"]
    Q --> QN["RMSNorm per query head"]
    K --> KN["RMSNorm per key head"]
    QN --> QR["RoPE: rotate by position"]
    KN --> KR["RoPE: rotate by position"]
    KR --> KE["Repeat each key head for its 2 query heads"]
    V --> VE["Repeat each value head for its 2 query heads"]
    QR --> S["Scores Q Kᵀ, causal mask, softmax of scores / √128"]
    KE --> S
    S --> C["Attention weights × values"]
    VE --> C
    C --> J["Join 16 heads: [B, T, 2,048]"]
    J --> O["out_proj: 2,048 to 1,024"]
```

With `attn_impl: sdpa`, the default in the recipes, PyTorch's fused kernel computes the scores,
mask, softmax and weighted sum in one call, without materializing the `[T, T]` matrix. During
cached decoding, the new keys and values are appended to the cache before the K/V heads are
repeated.

## End to end

The diagrams above joined into one path, at the sizes of the 0.6B preset, with layer 0
drawn out in full. The dotted arrows are the residual connections. The
[GPT-2](gpt2.md#end-to-end) and [Qwen4](qwen4.md#end-to-end) guides draw their models the
same way, for comparison.

```mermaid
flowchart TD
    ID["Token IDs [B, T]"] --> EMB["Look up each ID's row in the embedding table (151,936 × 1,024): [B, T, 1,024]"]
    EMB -->|"x [B, T, 1,024]"| N1

    subgraph L0["Layer 0"]
        N1["RMSNorm, scale only"]
        QP["W_query: 1,024 → 2,048 (16 heads × 128)"]
        KV["W_key, W_value: 1,024 → 1,024 each (8 heads × 128)"]
        QK["RMSNorm each query and key head. RoPE on all 128 channels, θ = 10⁶, from tables built once with the model (40,960 × 128)"]
        RP["Repeat each key and value head for its 2 query heads"]
        AT["Causal attention: softmax(QKᵀ / √128) · V. Join the 16 heads: [B, T, 2,048]"]
        AO["out_proj: 2,048 → 1,024"]
        R1["Add: x + attention output"]
        N2["RMSNorm, scale only"]
        F1["fc1: 1,024 → 3,072"]
        F2["fc2: 1,024 → 3,072"]
        SW["SiLU(fc1) × fc2, element-wise"]
        F3["fc3: 3,072 → 1,024"]
        R2["Add: x + feed-forward output"]
        N1 --> QP
        N1 --> KV
        QP -->|queries| QK
        KV -->|keys| QK
        QK -->|keys| RP
        KV -->|values| RP
        QK -->|queries| AT
        RP --> AT
        AT --> AO
        AO --> R1
        R1 -->|"x [B, T, 1,024]"| N2
        N2 --> F1
        N2 --> F2
        F1 --> SW
        F2 --> SW
        SW -->|"[B, T, 3,072]"| F3
        F3 --> R2
        R1 -.->|x| R2
    end

    EMB -.->|x| R1
    R2 -->|"[B, T, 1,024]"| L1["Layers 1–27: the same, each with its own weights"]
    L1 --> FN["Final RMSNorm"]
    FN --> HEAD["Vocabulary projection: 1,024 to 151,936, tied to the embedding table"]
    HEAD --> LOG["Next-token logits [B, T, 151,936]"]
```

Every layer's attention also receives the causal mask, built once per forward pass. With
`attn_impl: sdpa`, the default, PyTorch's kernel applies causality itself and ignores that
mask during a full forward pass. The QK-norm has one 128-wide scale for queries and one
for keys, shared by all heads.

The drawn head is tied, as in the released model and `load_qwen3_base`. The trainer's
default and every shipped Qwen3 recipe untie it, which gives the vocabulary projection its
own 151,936 × 1,024 matrix.

## Modules

| Module | Contents |
| --- | --- |
| [`model.py`](../src/llm_training/model/qwen3/model.py) | `QWEN3_0_6B`, `Qwen3Model`, `TransformerBlock`, `KVCache` |
| [`attention.py`](../src/llm_training/model/qwen3/attention.py) | `GroupedQueryAttention` (explicit, or `attn_impl: sdpa`) |
| [`layers.py`](../src/llm_training/model/qwen3/layers.py) | `RMSNorm`, SwiGLU `FeedForward` |
| [`rope.py`](../src/llm_training/model/qwen3/rope.py) | `compute_rope_params`, `apply_rope` |
| [`pretrained.py`](../src/llm_training/model/qwen3/pretrained.py) | pinned assets: `prepare_qwen3_base`, `load_qwen3_base` |
| [`family.py`](../src/llm_training/model/qwen3/family.py) | `Qwen3ModelConfig` and its validation; the `Family` the next-token trainer and inference use |
| [`tokenizer.py`](../src/llm_training/model/qwen3/tokenizer.py) | `Qwen3Tokenizer` (Hugging Face `tokenizers`, EOS `<\|endoftext\|>`); `Qwen3TextTokenizer`, the trainer's tiktoken-style interface |

`KVCache` is kept with the source forward pass. `lm/generation.py` does not use it yet: it
recomputes the whole context for each new token.

## Weights

The source of truth is `Qwen/Qwen3-0.6B-Base` (revision `da87bfb6`). The package loads
`rasbt/qwen3-from-scratch` (revision `8a3862b`), Raschka's conversion of that checkpoint into
this module's parameter names, so loading needs no name-mapping code. The file stores the tied
output head as a separate copy. `load_qwen3_state` checks that the copy equals the embedding
before both load into the one shared tensor. `tokenizer-base.json` is byte-identical to the
official `tokenizer.json` (same git blob, `443909a6`).

Lineage check (2026-10-26):

- Downloaded the official `model.safetensors` at `da87bfb6`. Its SHA-256 `cd2a5120…` matches
  the Hub's LFS hash.
- Renamed the converted `.pth` tensors with `tests/reference/qwen3_weights.to_hf_state`.
- All 310 tensors (596,049,920 values) are bit-identical, with the same bfloat16 dtype.
- The official file has no `lm_head.weight`, which confirms the tied head. The converted
  file's separate head equals its embedding.

## Verification

- **CI** (`tests/unit/test_qwen3.py`, no downloads):
  - On a tiny random configuration, the default model equals the frozen source
    (`tests/reference/qwen3_baseline.py`) bit for bit, both for a full forward pass and
    for KV-cached decoding.
  - SDPA, cached decoding, tying, strict loading and the bf16 → fp32 widening each have
    their own checks.
  - The preset matches the official `config.json`.
- **Oracle** (`tests/oracle/test_qwen3_oracle.py`, opt-in):
  - Hugging Face's `Qwen3ForCausalLM`, built from the official config, runs the same
    weights.
  - Tolerances were declared before the first run: rtol 1e-4 and atol 1e-3, identical
    argmax at every position, and cross-entropy within 1e-4.
  - First run (2026-10-26, CPU, FP32): the largest logit difference was 1.26e-4 (explicit
    attention 1.09e-4, SDPA 1.26e-4). Argmax was identical everywhere.
  - The tokenizer matched `tokenizers` on 7 strings covering whitespace, newlines,
    non-ASCII text, code, and embedded special tokens.

```bash
uv sync --group oracle
LLM_ORACLE=1 uv run pytest tests/oracle/test_qwen3_oracle.py -q
# or reuse an existing download without writing to it:
LLM_ORACLE=1 LLM_QWEN3_DIR=/path/to/reasoning-from-scratch/qwen3 uv run pytest tests/oracle/test_qwen3_oracle.py -q
```
