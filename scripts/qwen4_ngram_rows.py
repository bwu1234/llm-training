# Copyright 2026 The Qwen Team and The HuggingFace Inc. team, under Apache License 2.0
# (see LICENSES/transformers.txt). Modified: the n-gram hashing of Transformers v5.26.0's
# Qwen4MoeTextNGramEmbedding, ported from PyTorch to NumPy, with corpus counting added.
"""Show which rows of Qwen4-35B-A3B's n-gram table a phrase reads, and what else shares them.

Qwen4 hashes the bigram and trigram ending at each position into 16 rows of one shared
table (docs/qwen4.md, "The n-gram embedding"). This script reproduces that hashing from
the published constants, without the model's weights, then counts the bigrams and
trigrams of a local text corpus to show which of them land in the same rows.

It needs the release's tokenizer file, about 4.8 MB, kept under the git-ignored data/:

    curl -L --create-dirs -o data/qwen4/tiktoken.model \
        https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/tiktoken.model
    uv run python -m scripts.qwen4_ngram_rows --tokenizer data/qwen4/tiktoken.model \
        --text " New York City" --corpus data/tinystories/raw/TinyStories-train.txt

The hashing reimplements `Qwen4MoeTextNGramEmbedding` and its helpers, including the
splitmix64 constants, from Hugging Face Transformers v5.26.0,
src/transformers/models/qwen4_moe/modeling_qwen4_moe.py: Apache License 2.0, Copyright 2026
The Qwen Team and The HuggingFace Inc. team. It uses the release's config: vocabulary
248,320, n-grams up to 3, 8 hashes per n-gram size, base table size 10,000,000, seed 1234,
table rows padded to a multiple of 512, and the n-gram module at the model's first (and
only) PLE layer.
"""

import argparse
import collections
import math

import numpy as np
import tiktoken
from tiktoken.load import load_tiktoken_bpe

VOCAB_SIZE = 248_320
EOS = 248_044  # `eos_token_id`; it pads the context before a document starts
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 8
NGRAM_VOCAB_BASE = 10_000_000
SEED = 1234
PLE_LAYER_INDEX = 0
TABLE_ROW_MULTIPLE = 512  # `make_ngram_vocab_size_divisible_by`
DOCUMENT_SEPARATOR = "<|endoftext|>"

# The tokenizer's split pattern, from the release's tokenization_qwen4.py. Plain text uses
# only the base vocabulary, so no special tokens are needed here.
PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value):
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def multipliers():
    """One odd multiplier per position in the n-gram: current token, one back, two back.

    They are capped so that a token id times a multiplier fits in a signed 64-bit integer.
    """
    half_bound = ((1 << 63) - 1) // VOCAB_SIZE // 2
    base_seed = SEED + _PRIME_1 * PLE_LAYER_INDEX
    return [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(NGRAM_SIZE)
    ]


def _is_prime(value):
    if value < 2 or value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def head_tables():
    """Each hash head's table size (a prime just above 10,000,000) and its first row."""
    sizes, offsets, prime, total = [], [], NGRAM_VOCAB_BASE - 1, 0
    for _ in range((NGRAM_SIZE - 1) * HEADS_PER_NGRAM):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        sizes.append(prime)
        offsets.append(total)
        total += prime
    return np.array(sizes, dtype=np.int64), np.array(offsets, dtype=np.int64)


def shifted_tokens(tokens):
    """Token ids `s` positions back, for s = 0, 1, 2: a list of three arrays.

    As in the model's `_shift_right_ignore_eos`, positions before the start of the
    sequence, or before the most recent end-of-text token, read as end-of-text, so an
    n-gram never reaches into the previous document.
    """
    t = np.asarray(tokens, dtype=np.int64)
    history = np.concatenate([np.full(NGRAM_SIZE - 1, EOS, dtype=np.int64), t])
    positions = np.arange(len(history))
    eos_at = np.maximum.accumulate(np.where(history == EOS, positions, -1))
    segment_start = np.concatenate([[-1], eos_at[:-1]]) + 1
    in_segment = positions - segment_start
    out = []
    for s in range(NGRAM_SIZE):
        source = positions - s
        shifted = history[np.clip(source, 0, None)]
        shifted = np.where((in_segment >= s) & (source >= 0), shifted, EOS)
        out.append(shifted[NGRAM_SIZE - 1 :])
    return out


def mixed_ids(shifted, mults, n):
    """One number per position for the n-gram ending there: the XOR of each token id times
    its position's multiplier. It is below 2**63, and all 8 of the n-gram's hashes reduce it.
    """
    mixed = shifted[0] * mults[0]
    for s in range(1, n):
        mixed = np.bitwise_xor(mixed, shifted[s] * mults[s])
    return mixed


def ngram_rows(tokens, mults, sizes, offsets, shifted=None):
    """Rows of the shared table read at each position: [len(tokens), 16].

    Heads 0-7 hash the bigram ending at the position, heads 8-15 the trigram: the n-gram's
    mixed number modulo the head's prime, plus the head's first row.
    """
    shifted = shifted_tokens(tokens) if shifted is None else shifted
    blocks = []
    for n in range(2, NGRAM_SIZE + 1):
        mixed = mixed_ids(shifted, mults, n)
        heads = slice((n - 2) * HEADS_PER_NGRAM, (n - 1) * HEADS_PER_NGRAM)
        blocks.append(mixed[:, None] % sizes[heads] + offsets[heads])
    return np.concatenate(blocks, axis=1)


def ngram_keys(shifted, n):
    """One integer per position naming its n-gram: the token ids in base VOCAB_SIZE."""
    key = np.zeros_like(shifted[0])
    for s in reversed(range(n)):
        key = key * VOCAB_SIZE + shifted[s]
    return key


def key_tokens(key, n):
    """The token ids of an n-gram key, oldest first."""
    ids = []
    for _ in range(n):
        key, token = divmod(int(key), VOCAB_SIZE)
        ids.append(token)
    return ids[::-1]


def encoding(path):
    return tiktoken.Encoding(
        name="qwen4", pat_str=PAT_STR, mergeable_ranks=load_tiktoken_bpe(path), special_tokens={}
    )


def show(enc, ids):
    return "".join("⟨EOS⟩" if i == EOS else enc.decode([i]) for i in ids)


def count_corpus(enc, path, max_bytes, mults, sizes, offsets, targets):
    """Count the corpus's n-grams that land in the target rows, and its distinct n-grams.

    `targets` maps each head to the row the phrase reads there. Returns, per head, a
    Counter of the n-gram keys found in that row; per n-gram size, the number of distinct
    n-grams and how many of them share their mixed number (and so all 8 rows) with another;
    and the number of documents and tokens read.
    """
    with open(path, "rb") as f:
        text = f.read(max_bytes).decode("utf-8", errors="ignore")
    documents = [d for d in text.split(DOCUMENT_SEPARATOR) if d.strip()]
    found = {h: collections.Counter() for h in targets}
    keys = {2: [], 3: []}
    mixed = {2: [], 3: []}
    n_tokens = 0
    for tokens in enc.encode_ordinary_batch(documents):
        if not tokens:
            continue
        n_tokens += len(tokens)
        shifted = shifted_tokens(tokens)
        table = ngram_rows(tokens, mults, sizes, offsets, shifted)
        for n in (2, 3):
            k = ngram_keys(shifted, n)
            keys[n].append(k)
            mixed[n].append(mixed_ids(shifted, mults, n))
            for h in range((n - 2) * HEADS_PER_NGRAM, (n - 1) * HEADS_PER_NGRAM):
                hits = k[table[:, h] == targets[h]]
                found[h].update(hits.tolist())
    distinct, same_rows = {}, {}
    for n in keys:
        if not keys[n]:
            distinct[n] = same_rows[n] = 0
            continue
        k, first = np.unique(np.concatenate(keys[n]), return_index=True)
        distinct[n] = len(k)
        # Each distinct n-gram has one mixed number; the shortfall in distinct mixed numbers
        # is the number of n-grams that read exactly the same 8 rows as another one.
        same_rows[n] = distinct[n] - len(np.unique(np.concatenate(mixed[n])[first]))
    return found, distinct, same_rows, len(documents), n_tokens


def main():
    parser = argparse.ArgumentParser(
        description="Show the n-gram table rows a phrase reads in Qwen4-35B-A3B."
    )
    parser.add_argument("--tokenizer", required=True, help="the release's tiktoken.model")
    parser.add_argument("--corpus", help="a text file; documents separated by <|endoftext|>")
    parser.add_argument("--max-bytes", type=int, default=200_000_000)
    parser.add_argument("--text", default=" New York City")
    args = parser.parse_args()

    enc = encoding(args.tokenizer)
    mults = multipliers()
    sizes, offsets = head_tables()
    print(f"multipliers (current, previous, two back): {mults}")
    reached = int(sizes.sum())
    padded = -(-reached // TABLE_ROW_MULTIPLE) * TABLE_ROW_MULTIPLE
    print(f"table sizes: {sizes[0]:,} … {sizes[-1]:,}; rows the hashes reach: {reached:,}")
    print(
        f"rows in the checkpoint's table, padded to a multiple of {TABLE_ROW_MULTIPLE}: {padded:,}"
    )
    print(f"possible bigrams per row of one hash: {VOCAB_SIZE**2 / sizes[0]:,.0f}\n")

    tokens = enc.encode_ordinary(args.text)
    if not tokens:
        parser.error("--text must encode to at least one token")
    shifted = shifted_tokens(tokens)
    table = ngram_rows(tokens, mults, sizes, offsets, shifted)
    print(f"{args.text!r} → tokens {[(t, enc.decode([t])) for t in tokens]}\n")
    for pos in range(len(tokens)):
        for n in (2, 3):
            gram = key_tokens(ngram_keys(shifted, n)[pos], n)
            heads = range((n - 2) * HEADS_PER_NGRAM, (n - 1) * HEADS_PER_NGRAM)
            print(
                f"position {pos}, {n}-gram {show(enc, gram)!r}: rows {[int(table[pos, h]) for h in heads]}"
            )
    print()

    if not args.corpus:
        return
    last = len(tokens) - 1
    targets = {h: int(table[last, h]) for h in range(table.shape[1])}
    found, distinct, same_rows, n_docs, n_tokens = count_corpus(
        enc, args.corpus, args.max_bytes, mults, sizes, offsets, targets
    )
    print(f"corpus: first {args.max_bytes:,} bytes of {args.corpus}")
    print(f"  {n_docs:,} documents, {n_tokens:,} tokens")
    for n in (2, 3):
        print(
            f"  distinct {n}-grams: {distinct[n]:,}, or {distinct[n] / sizes[0]:.3f} per row of one hash;"
            f" {same_rows[n]:,} read the same 8 rows as another"
        )
    print()
    for n in (2, 3):
        own = int(ngram_keys(shifted, n)[last])
        heads = range((n - 2) * HEADS_PER_NGRAM, (n - 1) * HEADS_PER_NGRAM)
        print(
            f"the {n}-gram {show(enc, key_tokens(own, n))!r} occurs {found[heads[0]][own]:,} times; its rows:"
        )
        for h in heads:
            others = [(k, c) for k, c in found[h].most_common() if k != own]
            listed = ", ".join(f"{show(enc, key_tokens(k, n))!r} ×{c:,}" for k, c in others[:3])
            more = f" (+{len(others) - 3} more)" if len(others) > 3 else ""
            print(
                f"  hash {h % HEADS_PER_NGRAM}, row {targets[h]:>11,}: shared with {listed or 'nothing in the corpus'}{more}"
            )
        print()


if __name__ == "__main__":
    main()
