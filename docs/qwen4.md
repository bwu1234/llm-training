# Qwen4-35B-A3B architecture, compared with Qwen3

This page describes the language model inside Qwen4-35B-A3B and how it differs from Qwen3.
It is documentation only: the package does not implement Qwen4, and the released weights
can't be loaded here (see [Running it here](#running-it-here)). The [Qwen3 guide](qwen3.md)
describes the Qwen3 model this repo does implement.

**Scope.** It covers the text decoder. It leaves out the vision encoder (0.45B parameters)
and the multi-token-prediction (MTP) head, apart from their sizes.

**Sources**, read on 2026-12-05:

- The release `Qwen/Qwen4-35B-A3B` at revision
  [`849378c8`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920):
  `config.json`, the model card, and the safetensors headers. The headers give every
  tensor's shape, which is where the parameter counts below come from.
- The `qwen4_moe` code in Hugging Face Transformers
  [v5.26.0](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py),
  the release's reference implementation. Line links on this page point there as `modeling:L<line>`.

The `unsloth/Qwen4-35B-A3B-GGUF` repository holds the same model, quantized for llama.cpp.
This page uses the original release because GGUF files describe the model only in
llama.cpp's terms.

## At a glance

Qwen3-30B-A3B is the like-for-like comparison: the same width and about the same number
of parameters used per token. Qwen3-0.6B is the dense model this repo implements. Every
number in the two Qwen3 columns comes from the base releases' `config.json`. The
post-trained Qwen3-0.6B and Qwen3-30B-A3B, and this repo's Qwen3 preset, use a context of
40,960.

| | Qwen3-0.6B-Base | Qwen3-30B-A3B-Base | Qwen4-35B-A3B |
| --- | --- | --- | --- |
| Layers × width | 28 × 1,024 | 48 × 2,048 | 40 × 2,048 |
| Token mixing | full attention in every layer | full attention in every layer | 30 Gated DeltaNet (linear attention) and 10 Qwen Sparse Attention (QSA) layers, as 10 × (3 DeltaNet, 1 QSA) |
| Attention heads | 16 Q, 8 KV, `head_dim` 128 | 32 Q, 4 KV, `head_dim` 128 | QSA: 16 Q, 2 KV, `head_dim` 256. DeltaNet: 16 Q/K, 32 V, `head_dim` 128 |
| Attention output | joined heads to `out_proj` | same | multiplied by a learned sigmoid gate first, in both kinds of layer |
| Feed-forward | dense SwiGLU, width 3,072 | 128 experts, 8 per token, width 768 | 256 experts, 8 per token, width 512, plus one shared expert of width 512 |
| Residual stream | one stream, 1,024 wide | one stream, 2,048 wide | four lanes of 2,048 (8,192 values per token), mixed by learned gates |
| Normalization | RMSNorm before each sublayer, and a final RMSNorm | same | no per-block or final RMSNorm; each gated residual normalizes its own input |
| Positions | RoPE on all 128 channels, θ = 10⁶ | same | RoPE on 64 of 256 channels, θ = 10⁷, in QSA only. DeltaNet layers have no RoPE |
| Extra embedding | none | none | a hashed bigram and trigram embedding (20.5B parameters), added once before layer index 1 |
| Vocabulary | 151,936 | 151,936 | 248,320 (padded) |
| Output head | tied to the embedding | untied | untied |
| Context (`max_position_embeddings`) | 32,768 | 32,768 | 1,048,576 |

The model card says the community has used the Qwen4 architecture since the release of
Qwen3.8-Flash-Next. It cites a technical report, "On the Design of Qwen3.8-Next
Architecture: Evaluation, Efficiency, and Training Stability" (Qwen Team, August 2026),
which this page has not used.

## Where the parameters are

Measured from the safetensors headers of all 33 shards:

| Component | Parameters |
| --- | ---: |
| Routed experts: 40 layers × 256 experts × 3 × 2,048 × 512 | 32.212B |
| N-gram embedding table: 160,003,584 rows × 128 | 20.480B |
| Gated DeltaNet, 30 layers | 1.012B |
| MTP head | 0.859B |
| Token embedding: 248,320 × 2,048 | 0.509B |
| Output head: 248,320 × 2,048 | 0.509B |
| Vision encoder | 0.447B |
| Gated residuals, 81 of them | 0.343B |
| QSA attention, 10 layers | 0.273B |
| Shared experts | 0.126B |
| N-gram projections and convolution | 0.021B |
| Routers | 0.021B |
| QSA indexers | 0.013B |
| **Total** | **56.823B** |

Leaving out the n-gram table, the vision encoder and the MTP head gives 35.04B, the "35B" of
the name. A token uses 8 of the 256 routed experts, so about 3.3B parameters do arithmetic
for each token, the "A3B". That count leaves out the token embedding and the n-gram table,
which are looked up rather than multiplied. The model card lists the MTP head as "2B"
against the 0.86B measured here. Adding the shared embedding and output head, which the MTP
head reuses (`mtp_use_dedicated_embeddings: false`), would give about 1.9B: that is an
inference, not checked.

## Data flow

The outline is still Qwen3's: embed, run the blocks, project to the vocabulary. The residual
stream is what changes. Each token's 2,048-wide embedding vector is repeated four times
side by side, giving 8,192 values per token: four lanes, `R₁ … R₄`, that start identical. The weights
are not copied, only the activations. Each block reads and writes all four
lanes, and one last gated mix collapses them back to one before the output head.
Shapes are for one sequence of `T` tokens with batch `B`.

```mermaid
flowchart TD
    A["Token IDs [B, T]"] --> E["Look up each ID's row in the embedding table (248,320 × 2,048): [B, T, 2,048]"]
    E --> C["Repeat the last dimension 4 times: [B, T, 8,192], one tensor"]
    C --> L["40 blocks: 10 × (3 DeltaNet blocks, 1 QSA block)"]
    A --> P["Hashed bigram and trigram ids"]
    P --> L
    R["RoPE tables, 64 channels"] --> L
    L --> M["Final gated mix: 4 lanes to 1 [B, T, 2,048]"]
    M --> H["Vocabulary projection: 2,048 to 248,320, untied"]
    H --> O["Next-token logits [B, T, 248,320]"]
```

The n-gram ids reach only the block at index 1. The RoPE tables reach only the QSA blocks.

## End to end

The same path with layers 0, 1 and 3 drawn out in full. Layer 0 is a DeltaNet block with
its mixture of experts, layer 1 adds the n-gram embedding before its DeltaNet block, and
layer 3 is a QSA block. Layers 4 to 39 repeat layers 0 to 3 nine times, without
the n-gram step. The sections below explain each part:
[the four-lane residual](#the-four-lane-residual), [Gated DeltaNet](#gated-deltanet),
[QSA](#qwen-sparse-attention-qsa), [mixture of experts](#mixture-of-experts) and
[the n-gram embedding](#the-n-gram-embedding). The [Qwen3](qwen3.md#end-to-end) and
[GPT-2](gpt2.md#end-to-end) guides draw their models the same way, for comparison.

```mermaid
flowchart TD
    ID["Token IDs [B, T]"] --> EMB["Look up each ID's row in the embedding table (248,320 × 2,048): [B, T, 2,048]"]
    EMB --> REP["Repeat the last dimension 4 times: [B, T, 8,192], one tensor"]
    REP -->|"lanes R₁…R₄ [B, T, 8,192]"| GA0

    subgraph L0["Layer 0: a DeltaNet block"]
        GA0["Gated residual, read side: RMSNorm each lane, giving R̂ = [R̂₁ | R̂₂ | R̂₃ | R̂₄] (8,192). Gates G = sigmoid(W_u · SiLU(W_d · R̂ / 4)), 8,192 → 256 → 8,192. x = mean over the 4 lanes of Gᵢ ⊙ R̂ᵢ. Also the write scales sᵢ = 2 · sigmoid(W_w · R̂ / 4)"]
        DN1["in_proj_qkv: 2,048 → 8,192. Causal depthwise convolution (width 4), SiLU. Split into q, k (16 heads × 128) and v (32 heads × 128). L2-normalize q and k, divide q by √128"]
        DNG["in_proj_a, in_proj_b (2,048 → 32 each), in_proj_z (2,048 → 4,096). β = sigmoid(b), decay = exp(−exp(A_log) · softplus(a + dt_bias))"]
        DN4["Delta rule, one 128 × 128 state S per value head: S ← decay · S, then S ← S + k ⊗ β(v − Sᵀk), then o = Sᵀq"]
        DN5["RMSNorm each 128-wide head, × sigmoid(z). out_proj: 4,096 → 2,048"]
        WA0["Write back: Rᵢ ← Rᵢ + sᵢ · y, for each of the 4 lanes"]
        GM0["Gated residual, read side, with its own weights"]
        RT["Router: 2,048 → 256 scores, softmax, keep the top 8, renormalize to sum to 1. Run the 8 chosen experts, each SwiGLU 2,048 → 512 → 2,048, and sum them with those weights"]
        SH["Shared expert: SwiGLU 2,048 → 512 → 2,048, × sigmoid(w · x)"]
        WM0["Add the two. Write back: Rᵢ ← Rᵢ + sᵢ · y"]
        GA0 -->|"x [B, T, 2,048]"| DN1
        GA0 -.->|"Rᵢ, sᵢ"| WA0
        GA0 -->|x| DNG
        DN1 --> DN4
        DNG -->|"β, decay"| DN4
        DN4 -->|"o [B, T, 32, 128]"| DN5
        DNG -->|z| DN5
        DN5 -->|"y [B, T, 2,048]"| WA0
        WA0 -->|"[B, T, 8,192]"| GM0
        GM0 -->|"x [B, T, 2,048]"| RT
        GM0 -->|x| SH
        GM0 -.->|"Rᵢ, sᵢ"| WM0
        RT --> WM0
        SH --> WM0
    end

    subgraph L1["Layer 1: the n-gram embedding is added, then a DeltaNet block"]
        NG1["From the token IDs: the bigram and trigram ending at each token, each mixed into one number (XOR of token × odd multiplier) and taken modulo 8 primes near 10⁷. Look up those 16 rows of the n-gram table (160,003,584 × 128) and join them: e [B, T, 2,048]"]
        NGK["key_proj: 2,048 → 8,192, one key per lane. Gate per lane: RMSNorm(key) · RMSNorm(lane) ÷ √2,048, signed square root, sigmoid"]
        NGV["value_proj: 2,048 → 2,048"]
        NGM["Gated value: gate × value in each lane [B, T, 8,192]. Add a causal depthwise convolution (width 4, dilation 3, SiLU) of its RMS-normalized copy"]
        NGA["Add the result to the lanes: R ← R + n-gram contribution"]
        L1B["DeltaNet block, as layer 0"]
        HIN["Lanes R"]
        HIN -->|R| NGK
        HIN -.->|R| NGA
        NG1 --> NGK
        NG1 --> NGV
        NGK --> NGM
        NGV --> NGM
        NGM --> NGA
        NGA --> L1B
    end

    WM0 -->|"[B, T, 8,192]"| HIN
    L1B --> L2["Layer 2: DeltaNet block, as layer 0"]
    L2 -->|"[B, T, 8,192]"| GA3

    subgraph L3["Layer 3: a QSA block"]
        GA3["Gated residual, read side"]
        QP["q_proj: 2,048 → 8,192, queries (16 × 256) and a gate (16 × 256). k_proj, v_proj: 2,048 → 512 each (2 KV heads × 256). RMSNorm each query and key head. RoPE on the first 64 of 256 channels, θ = 10⁷"]
        IX1["Indexer: 2,048 → 640, 4 query heads and 1 key head of 128. Keys averaged over blocks of 4 tokens, RMSNorm, RoPE at the block's start. Queries RMSNorm, RoPE"]
        IX2["Score each complete block up to the query: sum over the 4 heads of ReLU(q · k), ÷ √128. Keep the top 512, plus the query's own block, from its start up to and including the query, while that block is incomplete"]
        AT["Grouped-query attention over the kept keys only: [B, T, 4,096]. × sigmoid(gate). o_proj: 4,096 → 2,048"]
        WA3["Write back: Rᵢ ← Rᵢ + sᵢ · y"]
        M3["Gated residual, mixture of experts, write back, as in layer 0"]
        GA3 -->|"x [B, T, 2,048]"| QP
        GA3 -->|x| IX1
        IX1 --> IX2
        QP -->|"q, k, v, gate"| AT
        IX2 -->|"which keys each query may use"| AT
        AT -->|"y [B, T, 2,048]"| WA3
        GA3 -.->|"Rᵢ, sᵢ"| WA3
        WA3 --> M3
    end

    M3 --> L4["Layers 4–39: 9 × (3 DeltaNet blocks, 1 QSA block)"]
    L4 -->|"[B, T, 8,192]"| FIN["Final gated mix, read side only, no write-back: 4 lanes to 1. No final RMSNorm"]
    FIN -->|"[B, T, 2,048]"| HEAD["Vocabulary projection: 2,048 to 248,320, untied"]
    HEAD --> LOG["Next-token logits [B, T, 248,320]"]
```

Every block writes to the lanes twice: once after its token mixer and once after its
mixture of experts. In each, `x` is the 2,048-wide input the gated residual hands the
sublayer and `y` is the sublayer's output. The dotted arrows carry the unnormalized lanes
`Rᵢ` and the write scales `sᵢ` past the sublayer. The RoPE tables are computed once from the
positions and used by every QSA layer's attention and indexer. Not drawn: the padding
masks. Padded positions are zeroed at the DeltaNet input and in the n-gram gated value, and
padded token ids are hashed as end-of-text.

## The four-lane residual

In Qwen3 a block computes `x + f(RMSNorm(x))` twice (GPT-2 does the same with LayerNorm), once with attention as
`f` and once with the feed-forward. Qwen4 replaces each of those with a gated residual
([`Qwen4MoeTextGatedResidual`, modeling:L1491](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1491)).
The model card calls it a "Gated Residual" with 4 branches; the code's names
(`hyper_connection`, `hc_count`) refer to hyper-connections.

Write the four lanes as `R₁ … R₄`, each 2,048 wide. In memory they are one 8,192-wide
tensor, lane `i` being its `i`-th 2,048-wide slice. Each gated residual wraps one sublayer
`f`, has its own weights, and does this at every position:

1. **Normalize each lane** on its own: RMSNorm over each 2,048-wide slice, with its own
   gains (`hc_norm`). Call the results `R̂₁ … R̂₄`, and their concatenation
   `R̂ = [R̂₁ | R̂₂ | R̂₃ | R̂₄]`, 8,192 wide.
2. **Pick the sublayer's input.** A low-rank projection of the whole of `R̂` gives one gate
   between 0 and 1 for every channel of every lane:
   `G = σ(W_u · SiLU(W_d · R̂ / 4))`, with `W_d` 8,192 → 256 (`input_mix_weight_down`) and
   `W_u` 256 → 8,192 (`input_mix_weight_up`). With `Gᵢ` the `i`-th 2,048-wide slice of `G`,
   the sublayer's input is `x = ¼ Σᵢ Gᵢ ⊙ R̂ᵢ`: one 2,048-wide vector. Because `W_d` reads
   all four lanes, each lane's gate depends on every lane.
3. **Compute the write scales**, also from `R̂` and before the sublayer runs:
   `s = 2σ(W_w · R̂ / 4)`, with `W_w` 8,192 → 4 (`block_inject_weight`). Each `sᵢ` is
   between 0 and 2.
4. **Run the sublayer**: `y = f(x)`, with `f` the token mixer or the MoE.
5. **Write back.** Lane `i` becomes `Rᵢ + sᵢ · y`. Every lane gets the same `y`, each at
   its own strength.

Step 5 adds to the unnormalized lanes `Rᵢ`, not to `R̂ᵢ`, as a pre-norm block does. The normalization in step
1 takes the place of Qwen3's two per-block RMSNorms. The model's final mix is a gated
residual without steps 3 to 5: it returns `x`, which goes straight to the output head. That is why
the checkpoint has no `model.norm`.

```mermaid
flowchart TD
    H["Lanes R₁…R₄ [B, T, 8,192]"] --> N["RMSNorm per lane: R̂ = [R̂₁ | R̂₂ | R̂₃ | R̂₄]"]
    N --> W["Gates G = σ(W_u · SiLU(W_d · R̂ / 4)): 8,192 → 256 → 8,192"]
    N --> X["x = ¼ Σᵢ Gᵢ ⊙ R̂ᵢ [B, T, 2,048]"]
    W --> X
    X --> F["Sublayer f: token mixer or MoE"]
    N --> G["Write scales s = 2σ(W_w · R̂ / 4), one per lane"]
    F --> U["Rᵢ + sᵢ · f(x), for each lane"]
    G --> U
    H --> U
    U --> O["Lanes out [B, T, 8,192]"]
```

The gated residuals are 0.34B parameters in total, a quarter more than the 10 QSA layers'
0.27B.

## One block

([`Qwen4MoeTextDecoderLayer`, modeling:L1522](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1522))

1. Only in the block at index 1, the n-gram embedding is added to all four lanes
   ([below](#the-n-gram-embedding)).
2. A gated residual around the token mixer. Blocks 3, 7, 11, …, 39 use QSA; the other 30
   use Gated DeltaNet.
3. A gated residual around the mixture of experts. Every block has one.

### Gated DeltaNet

([`Qwen4MoeTextGatedDeltaNet`, modeling:L461](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L461))

A DeltaNet layer replaces the growing key-value cache with a fixed-size state: for each
value head, a 128 × 128 matrix `S` that maps keys to values. Each token reads from `S` and
then corrects it.

- **Projections.** One matrix maps 2,048 to 8,192: queries (16 heads × 128), keys (16 × 128)
  and values (32 × 128). A causal depthwise convolution, width 4 with SiLU, runs over all
  8,192 channels, so each token sees the three before it. Each query and key head serves two
  value heads, as grouped-query attention shares K/V heads.
- **Gates per token and value head.** `β = sigmoid(b)` sets how strongly this token writes.
  A decay `exp(−exp(A_log) · softplus(a + dt_bias))`, between 0 and 1, sets how much of the
  old state survives.
- **The update** ([`torch_recurrent_gated_delta_rule`, modeling:L385](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L385)).
  With `q` and `k` L2-normalized and `q` divided by √128:

  ```text
  S ← decay · S                        # forget a little
  S ← S + k ⊗ β (v − Sᵀk)              # move the value stored under k toward v
  o = Sᵀq                              # read
  ```

  The middle line is the delta rule. Plain linear attention would add `k ⊗ v`; this adds
  only the error between `v` and what `S` already returns for `k`. Training and prefill use
  an equivalent chunked form ([modeling:L243](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L243)).
- **Output.** Each 128-wide head output is RMS-normalized and multiplied by `sigmoid(z)`,
  where `z` is another projection of the block input. The heads are then joined (4,096) and
  projected to 2,048. Qwen4 uses a sigmoid gate here (`output_gate_type: "sigmoid"`). The
  Qwen3.5 code in Raschka's `ch05/16_qwen3.5/` uses SiLU, so it can't be reused unchanged.

Nothing here encodes position. Order comes from the convolution and the recurrence.

### Qwen Sparse Attention (QSA)

([`Qwen4MoeTextAttention`, modeling:L1399](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1399))

QSA starts as Qwen3's attention: grouped-query heads (16 Q, 2 KV, each 256 wide), RMSNorm on
each query and key head, then RoPE. It changes three things:

- **Partial RoPE.** Only the first 64 of each head's 256 channels are rotated, with
  θ = 10,000,000 and the same split-halves layout as Qwen3. The rotation tables support
  separate time, height and width positions for images (`mrope_section`). For text, all
  three positions are the token index, and this reduces to ordinary RoPE.
- **An output gate.** `q_proj` is twice as wide as the heads need. Its extra half is a
  per-channel gate, and the joined head outputs are multiplied by its sigmoid before `o_proj`.
- **Sparse key selection.** An indexer
  ([`Qwen4MoeTextQSAIndexer`, modeling:L1292](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1292))
  chooses which earlier tokens each query may attend to:
  1. It projects the block input to 4 small query heads and 1 shared key head, each 128
     wide.
  2. Keys are pooled in blocks of 4 consecutive tokens: averaged, RMS-normalized, and
     rotated at the block's first position.
  3. Queries are RMS-normalized and rotated at their own position. A block's score for a
     query is the sum over the 4 heads of `ReLU(q · k)`, divided by √128.
  4. The top 512 complete blocks up to the query are kept (2,048 tokens, the "budget"),
     plus the query's own block while it is unfinished: from the block's start up to and
     including the query, so at most 2 earlier tokens and the query itself. A query at
     the last position of a block (3, 7, 11, …) completes its block, so that block competes
     with the others. Past 512 blocks it can lose, and the query then doesn't attend to
     itself.

  This resembles the lightning indexer of DeepSeek Sparse Attention, which Raschka's
  `ch04/09_dsa/` implements: ReLU scores summed over heads against one shared key, then
  top-k. It differs in two ways: DSA weights each head's score by a learned per-token
  scalar, which QSA doesn't, and QSA scores pooled 4-token blocks rather than single tokens.
  Attention then runs with a mask that allows only those keys
  ([`select_compression_indices`, modeling:L1182](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1182)).

QSA is exact attention until a query has more than 512 complete blocks before it, about
2,048 tokens: up to there every block fits in the budget and is kept. Beyond that, each
query attends to at most 2,051 keys. The indexer still scores every earlier block, but with
4 heads of 128 channels, at one quarter of the token count.

### Mixture of experts

([`Qwen4MoeTextSparseMoeBlock`, modeling:L728](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L728))

- **Routing.** A linear router scores 256 experts and applies softmax. The top 8 are kept and
  their weights renormalized to sum to 1. `norm_topk_prob` isn't in `config.json`; its
  default is `True`
  ([configuration:L164](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py#L164)).
- **Experts.** Each expert is a SwiGLU feed-forward, 2,048 → 512 → 2,048: Qwen3's
  feed-forward at a sixth of the 0.6B model's width.
- **Shared expert.** One more SwiGLU of width 512 runs for every token. A per-token
  `sigmoid(w · x)` scales its output before it is added to the routed experts' sum.

Compared with Qwen3-30B-A3B (128 experts of width 768, no shared expert), Qwen4's experts are
twice as many and two-thirds as wide. The hidden width a token passes through drops from
8 × 768 = 6,144 to 8 × 512 + 512 = 4,608. Each layer stores 805M expert parameters, against
604M.

## The n-gram embedding

([`Qwen4MoeTextNGramEmbedding`, modeling:L796](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L796);
[`Qwen4MoeTextPLELayer`, modeling:L912](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L912))

The largest new component holds 20.5B parameters but does almost no arithmetic. It is a
lookup table for short phrases, read once per token and added to the lanes at the input
of the block at index 1. The config's `ple_layer_ids: [2]` is 1-based, and the code calls
the component PLE.

### What it adds

The token embedding gives "City" the same vector wherever it appears. Whether this "City"
belongs to "New York City" has to be worked out by the early layers, through attention and
the feed-forward. Often a phrase means something its parts don't: "hot dog", "New York", or
a rare word the tokenizer splits into three pieces.

The n-gram table gives each phrase its own learned vector. At every position it looks up
the bigram that ends there (the previous token and the current one) and the trigram (the
two previous tokens and the current one). It only looks backward.

Adding the two token embeddings, `e(York) + e(City)`, would not do the same job:

- **Order is lost.** "York City" and "City York" get the same sum.
- **Nothing new is added.** The sum is computed from vectors the model already has, the
  current token's embedding and one that attention can fetch from the previous position. A
  separate row per phrase is a parameter of its own, free to store what the parts don't
  predict. That is the new capacity: 20.5B parameters of phrase memory.

### Why the rows are hashed

There are 248,320² ≈ 6.2 × 10¹⁰ possible bigrams and about 1.5 × 10¹⁶ trigrams, far too
many for a row each. Instead, each n-gram is hashed, turned by a fixed formula into a row
number, so the table has a fixed size whatever text it meets.

A toy version, with an 11-row table and multipliers 3 and 5 chosen arbitrarily:

```text
token ids:   York = 7, City = 4
multipliers: current token × 3, previous token × 5

bigram (York, City):   City × 3 = 12,   York × 5 = 35
                       12 XOR 35 = 47        XOR mixes the bits of the two numbers
                       47 mod 11 = 3    →    row 3
```

- **One multiplier per position**, so order matters: (City, York) gives
  `21 XOR 20 = 1`, row 1.
- **Modulo the table size**, so any number folds into a valid row.
- **The same formula every time**, so every occurrence of "York City" reads and trains the
  same row, and that row comes to store something about "York City".

In Qwen4 the multipliers are 23,703,573,157,769 for the current token, 20,109,073,645,365
for the previous one and 8,052,911,324,071 for the one before that. They are not learned and
mean nothing in themselves:

- They come from a pseudo-random generator, splitmix64, seeded with the config's `seed`, 1234.
- They are odd, and capped at 2⁶³ ÷ 248,320 so that a token id times a multiplier never
  overflows a 64-bit integer.
- The checkpoint stores them (`layer_multipliers`), so inference uses exactly the values
  training did.

Each table size is a prime: 10,000,019 for the first hash, up to 10,000,339 for the last.
Before the start of a sequence, and before the most recent end-of-text token, the context
reads as end-of-text, so an n-gram never reaches into the previous document. The tokenizer
matters too: " New" with a leading space, as in running text, is a different token from
"New" at the start of a text, so the two begin different trigrams.

### Eight hashes, and what shares a row

With about 10 million rows for 6 × 10¹⁰ possible bigrams, about 6,166 possible bigrams map
to each row of one hash. Collisions are certain. Two things keep them from erasing the signal:

- **Each n-gram is hashed 8 times**, each with its own prime and its own region of the
  table: 16 rows per position, 8 for the bigram and 8 for the trigram. A row is shared with
  a different set of n-grams in each region. The model reads all 16 rows together, 16 × 128
  values concatenated into one 2,048-wide vector `e`. For two given n-grams to read the same
  vector they would have to collide in all 8 regions, which happens with odds of about
  (1/10⁷)⁸.
- **A row is trained by every n-gram that lands in it, in proportion to frequency.** In
  real text a few phrases are very common and most are rare, so a row mostly stores
  whichever frequent phrase uses it.

An example, from [`scripts/qwen4_ngram_rows.py`](../scripts/qwen4_ngram_rows.py) run over
WikiText-103's training split: 29,444 Wikipedia articles, 123.6M Qwen4 tokens. (Its text
has spaces around punctuation, as WikiText's does.) " York City" occurs 5,687 times. Its 8
bigram rows are shared with these bigrams from the same corpus:

| Hash | Row | Other bigrams in that row (occurrences) |
| ---: | ---: | --- |
| 0 | 6,532,704 | " dinosaurs such" (26), " silent spectacular" (1) |
| 1 | 13,290,904 | " equal populations" (1), "port reportedly" (1) |
| 2 | 26,682,391 | " each speaker" (3), " lengthy lava" (1) |
| 3 | 39,484,098 | none |
| 4 | 42,506,868 | none |
| 5 | 56,189,904 | " and Edition" (2), " Political Awakening" (1) |
| 6 | 68,036,618 | " former contains" (5), " discourage Sh" (1) |
| 7 | 75,397,641 | "ling pricing" (1) |

Six of the 8 rows are shared with unrelated phrases, a different set in each, and in all of
them " York City" is by far the most frequent. The trigram " New York City" (5,432 times) is the
same: its busiest row also holds " and the lower" (192 times). That row says mostly
"New York City", which is noise for " and the lower". The two phrases share no other row.
Each of the other 7 rows of " and the lower" is shared with different phrases, and in each
it is the most frequent: 192 occurrences against at most 3 for any other phrase there.

So the signal is clean for frequent phrases and noisy for rare ones. The model still has the
exact token embeddings and attention, which see the true tokens, and it learns how far to
trust the n-gram vector; the per-lane gate below is one way it can turn the vector down.
That last point is a reading of the design, not something measured here.

This corpus holds 0.9 distinct bigrams per row of one hash. Qwen hasn't published its
training data, but a model this size trains on far more than 124M tokens, so its rows are
shared by many more n-grams. What carries over is the frequency argument, not these counts.

### Never-seen n-grams

There is no separate entry for an unseen phrase. Every n-gram, seen in training or not,
goes through the same formula and reads 16 existing rows. What it finds there is whatever
other n-grams trained those rows: noise, not a marker that says "unknown".

The same script over the first 200 MB of TinyStories (48.0M tokens of children's stories)
shows the case: " New York City" never occurs. Of its 8 trigram rows, 5 hold no trigram
from that corpus. The other 3 hold " her mum replied" (22 times), "When Blur" after a line break (1) and
" in smiles and" (1). A model trained only on this text would read untrained rows and
another phrase's rows for " New York City".

This isn't a new situation at inference time. Training text is full of n-grams seen once
or twice, whose rows are dominated by other phrases, so the model is trained throughout on
positions where the n-gram vector carries little about the phrase at hand.

### How the vector enters the lanes

1. **One value.** `e` is projected to one 2,048-wide value: what the phrase contributes.
2. **A gate per lane.** `e` is also projected to four keys, one per lane. Each key is
   compared with its lane's activations, both RMS-normalized, by a dot product divided by
   √2,048. A signed square root and a sigmoid turn the result into a gate between 0 and 1,
   which scales the value written to that lane.
3. **Local mixing.** A causal depthwise convolution, width 4 with dilation 3, reads an
   RMS-normalized copy of the gated values at positions `t`, `t−3`, `t−6` and `t−9`, then applies SiLU. Its output is
   added to the gated values, and the sum is added to the four lanes.

The model card's claim of better quality "without extra compute or accelerator memory
overhead" rests on the lookup. It does almost no arithmetic, and each token reads only 16
of the table's 160M rows. Transformers' code lets the table sit on a different device from
the rest of the model, for example in host memory.

### Reproducing the example

The script needs only the release's tokenizer file, not the weights. `data/` is git-ignored:

```bash
curl -L --create-dirs -o data/qwen4/tiktoken.model \
    https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/tiktoken.model
uv run python -m scripts.qwen4_ngram_rows --tokenizer data/qwen4/tiktoken.model --text " New York City" \
    --corpus data/tinystories/raw/TinyStories-train.txt
```

Its tokenizer gives the same ids as the release's `tokenizer-compat/tokenizer.json` on four
mixed test strings. Its row numbers are identical to those of Transformers' own
`Qwen4MoeTextNGramEmbedding`, built with the release config and given a stub in place of the
table, on 2,000 random tokens that include 119 end-of-text boundaries. For the WikiText-103
run, the two training Parquet files of `Salesforce/wikitext`, `wikitext-103-raw-v1`, were
joined into one text file with `<|endoftext|>` before each article after the first. An
article starts at each top-level title line, ` = Title = `. The file was passed with
`--max-bytes 600000000`, which covers all of it.

## Normalization

Every RMSNorm in Qwen4 except DeltaNet's output norm multiplies by `1 + w`, with `w`
initialized to zero
([modeling:L76](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L76)).
Qwen3 multiplies by `w`, initialized to one: this repo's `RMSNorm` stores it as `scale`. The
two compute the same function, but a checkpoint stores `w` in one convention or the other,
so a port that loads Qwen4 weights into a Qwen3-style norm must add 1. DeltaNet's gated
output norm stores plain `w`
([modeling:L104](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L104)).

## Memory for long contexts

The cache that decoding keeps, counted in stored values and worked out from the shapes above
(not measured):

| | Grows by, per token | Fixed size |
| --- | ---: | ---: |
| Qwen3-0.6B: 28 layers × K and V × 8 heads × 128 | 57,344 | none |
| Qwen3-30B-A3B: 48 × 2 × 4 × 128 | 49,152 | none |
| Qwen4-35B-A3B: QSA K and V, 10 × 2 × 2 × 256 | 10,240 | |
| Qwen4-35B-A3B: QSA indexer, one pooled 128-wide key per 4 tokens, 10 layers | 320 | |
| Qwen4-35B-A3B: DeltaNet states, 30 × 32 heads × 128 × 128, and convolution state | | about 16.5M |

Per token, Qwen4's cache grows about 4.7 times more slowly than Qwen3-30B-A3B's. Its DeltaNet
state is as large as Qwen3-30B-A3B's cache for about 340 tokens, so the saving starts within
the first few hundred tokens. The QSA keys and values are all stored, but beyond 2,048 tokens
each query reads only the ones the indexer chose.

## Running it here

- **The released weights: not feasible.** The checkpoint is 113.6 GB in bfloat16, about
  227 GB in the float32 this package trains in. The machine has 64 GB.
- **A Qwen4 preset in the [architecture explorer](architecture-explorer.md): possible, and
  [deferred](backlog.md#deferred-by-choice).** The explorer traces this package's own model
  code, so Qwen4 would first have to be implemented as a family under `model/qwen4/`. Its
  mixture-of-experts dispatch would also have to run on PyTorch's `meta` device, where
  data-dependent shapes fail. Transformers' default eager dispatch uses `nonzero()`, which
  raises there.

The MTP head, left out above, is one more QSA block with its own MoE and gated residuals. Its
tensor names (`pre_fc_norm_hidden`, `pre_fc_norm_embedding`, `fc_hidden`, `fc_embedding`)
suggest it combines a final hidden state with a token embedding, as multi-token-prediction
heads usually do: an inference, since Transformers has no MTP code and skips these weights
on load. The unsloth GGUF repository ships them separately, in its `MTP/` folder.
