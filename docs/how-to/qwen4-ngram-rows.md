# Reproduce the Qwen4 n-gram examples

[The Qwen4 guide](../qwen4.md#the-n-gram-embedding) shows which rows of Qwen4-35B-A3B's n-gram
table " New York City" reads, and which other phrases in WikiText-103 and TinyStories share
them. `scripts/qwen4_ngram_rows.py` produces those tables. It needs the release's tokenizer
file, not the 113.6 GB of weights. `data/` is git-ignored.

## Get the tokenizer

```bash
curl -L --create-dirs -o data/qwen4/tiktoken.model \
    https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/tiktoken.model
```

The file is about 4.8 MB. The URL pins the revision the guide was written from.

## Look up a phrase's rows

```bash
uv run python -m scripts.qwen4_ngram_rows --tokenizer data/qwen4/tiktoken.model --text " New York City"
```

It prints the 16 rows read at each position: 8 for the bigram ending there and 8 for the
trigram. Keep the leading space: " New" in running text is a different token from "New" at
the start of a text, so the two start different trigrams.

## Count what shares the rows in TinyStories

Download TinyStories first. `prepare` puts the raw text at
`data/tinystories/raw/TinyStories-train.txt` (about 1.9 GB, once; see
[Train a model with readable output](train-tinystories.md)):

```bash
uv run llm-training prepare --config configs/tinystories_51m.yaml
```

Then:

```bash
uv run python -m scripts.qwen4_ngram_rows --tokenizer data/qwen4/tiktoken.model --text " New York City" \
    --corpus data/tinystories/raw/TinyStories-train.txt
```

`--max-bytes` defaults to 200,000,000, the first 200 MB, which the guide's numbers use.

## Count what shares the rows in WikiText-103

The script reads one text file with `<|endoftext|>` between documents. Build one from the two
training Parquet files of `Salesforce/wikitext`, config `wikitext-103-raw-v1`:

```bash
for i in 0 1; do
  curl -L --create-dirs -o data/wikitext/train-0000$i-of-00002.parquet \
    https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-0000$i-of-00002.parquet
done
uv run --with pyarrow python - <<'EOF'
import re
import pyarrow.parquet as pq

title = re.compile(r"^ = [^=].* = $")
n, prev = 0, ""
with open("data/wikitext/wikitext-103-train.txt", "w", encoding="utf-8") as out:
    for i in (0, 1):
        rows = pq.read_table(f"data/wikitext/train-0000{i}-of-00002.parquet").column("text").to_pylist()
        for j, row in enumerate(rows):
            following = rows[j + 1] if j + 1 < len(rows) else ""
            if title.match(row.rstrip("\n")) and prev == "" and following == "":
                if n:
                    out.write("<|endoftext|>")
                n += 1
            out.write(row)
            prev = row
print(n, "articles")
EOF
uv run python -m scripts.qwen4_ngram_rows --tokenizer data/qwen4/tiktoken.model --text " New York City" \
    --corpus data/wikitext/wikitext-103-train.txt --max-bytes 600000000
```

An article starts at a top-level title row, ` = Title = `, with an empty row on each side. The
empty rows matter: about 970 lines inside articles, such as ` = Position ; GP = ` in hockey
statistics legends, have the title's form but not its empty neighbours. The rule finds
28,472 articles; the dataset's paper (Merity et al., 2016, Table 1) gives 28,475.
`--max-bytes 600000000` covers the whole file.

The output lists, per hash, the row the phrase reads and the most frequent other n-grams in
that row. It also reports how many distinct n-grams in the corpus read exactly the same 8 rows
as another one.
