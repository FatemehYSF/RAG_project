*This project has been created as part of the 42 curriculum by fyousefi*

# RAG against the machine

> Ask a question about the vLLM codebase, get the exact source locations and
> an answer grounded in them.

| | |
|---|---|
| **Corpus** | vLLM 0.10.1: 1969 `.py`, `.md` and `.txt` files → 18153 chunks |
| **Retrieval** | BM25 (`rank-bm25`) |
| **Model** | `Qwen/Qwen3-0.6B` |
| **Recall@5** | docs **0.840** (required 0.80) · code **0.677** (required 0.50) |
| **Speed** | index 37 s (limit 5 min) · 199 searches 31 s (limit 90 s) |

**Contents:**
[Description](#description) ·
[Instructions](#instructions) ·
[Example usage](#example-usage) ·
[System architecture](#system-architecture) ·
[Chunking strategy](#chunking-strategy) ·
[Retrieval method](#retrieval-method) ·
[Answer generation](#answer-generation) ·
[Performance analysis](#performance-analysis) ·
[How it was verified](#how-it-was-verified) ·
[Design decisions](#design-decisions) ·
[Challenges faced](#challenges-faced) ·
[Resources](#resources)

---

## Description

A Retrieval-Augmented Generation (RAG) system for the
vLLM 0.10.1 codebase.

A small language model does not know vLLM, and asked directly it invents
answers. So instead of making the model *know*, we make it *read*:

| Stage | What happens |
|---|---|
| 1. **Indexing** | Python, Markdown and text files are cut into chunks and stored in a BM25 index |
| 2. **Retrieval** | a question returns the top-k chunks, as source locations (file path + character range) |
| 3. **Augmenting** | the text of those chunks is put in the model's prompt |
| 4. **Generating** | Qwen answers using only that text, or says it doesn't know |

Retrieval quality is measured with recall@k against reference datasets.

---

## Instructions

**Requirements:** [uv](https://docs.astral.sh/uv/) (it installs Python 3.12
itself) and a few GB of free disk space (PyTorch, plus the Qwen model, about
1.2 GB, downloaded on the first `answer` run).

```bash
make install        # runs: uv sync
```

**Data** (not in the repository), for example from the provided archives:

```bash
mkdir -p data/raw data/datasets
unzip -q vllm-0.10.1.zip -d data/raw
unzip -q datasets_public.zip -d data/tmp
mv data/tmp/datasets_public/public/* data/datasets/ && rm -rf data/tmp
```

```
data/raw/vllm-0.10.1/...                  the corpus
data/datasets/UnansweredQuestions/*.json  questions
data/datasets/AnsweredQuestions/*.json    questions + correct sources
```

### Commands

Run as `uv run python -m src <command> [options]`:

| Command | What it does |
|---|---|
| `index [--max_chunk_size 2000]` | chunk `data/raw/`, save the index to `data/processed/index.pkl` (max 2000) |
| `search <query> [--k 10]` | top-k sources for one question (`StudentSearchResults` JSON) |
| `search_dataset --dataset_path P --save_directory D [--k 10]` | search a whole dataset, write `D/<dataset file name>` |
| `answer <query> [--k 10]` | retrieve and answer one question (`StudentSearchResultsAndAnswer` JSON) |
| `answer_dataset --student_search_results_path P --save_directory D` | answer every question of a `search_dataset` output |
| `evaluate --student_search_results_path P --dataset_path P` | our own Recall@1/3/5/10 |

Folders can be changed with `--raw_directory` (default `data/raw`) and
`--index_directory` (default `data/processed`).

| Makefile | Runs |
|---|---|
| `make install` | `uv sync` |
| `make run ARGS='search "lora"'` | `uv run python -m src $(ARGS)` (default: `index`) |
| `make debug ARGS=...` | the same, inside `pdb` |
| `make lint` | `flake8 .` and `mypy .` with the required flags |
| `make clean` | removes `__pycache__` and `.mypy_cache` |

### Official evaluation (moulinette, Linux)

The moulinette is a separate Linux program from `moulinette.zip`; this
project never imports or calls it. After `index` and `search_dataset`, run it
from the repository root:

```bash
unzip moulinette.zip && mv moulinette-ubuntu moulinette && chmod +x moulinette   # or moulinette-fedora

./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000

./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    data/datasets/AnsweredQuestions/dataset_code_public.json \
    --k 10 --max_context_length 2000
```

Expected: `Student data is valid: True`, and Recall@5 of at least 0.80 (docs)
and 0.50 (code).

---

## Example usage

```bash
$ uv run python -m src index
Indexed 18153 chunks
Ingestion complete! Indices saved under data/processed/

$ uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 --save_directory data/output/search_results/UnansweredQuestions
Loaded 100 questions
Saved student_search_results to data/output/search_results/UnansweredQuestions/dataset_docs_public.json

$ uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
Recall@1: 0.560
Recall@3: 0.730
Recall@5: 0.840
Recall@10: 0.840
```

<details>
<summary><b>search</b>: one question → source locations</summary>

```bash
$ uv run python -m src search "How do I load a LoRA adapter?" --k 2
{
  "search_results": [
    {
      "question_id": "...",
      "question": "How do I load a LoRA adapter?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
          "first_character_index": 4695,
          "last_character_index": 6100
        },
        {
          "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
          "first_character_index": 6100,
          "last_character_index": 8100
        }
      ]
    }
  ],
  "k": 2
}
```
</details>

<details>
<summary><b>answer</b> and <b>answer_dataset</b>: a grounded answer</summary>

```bash
$ uv run python -m src answer "How do I load a LoRA adapter?" --k 3
{
  "search_results": [
    {
      "question_id": "...",
      "question": "How do I load a LoRA adapter?",
      "retrieved_sources": [ ... ],
      "answer": "To load a LoRA adapter, send a POST request to the `/v1/load_lora_adapter` endpoint with the name and path to the LoRA adapter."
    }
  ],
  "k": 3
}

$ uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
Loaded 100 questions
Saved student_search_results_and_answer to data/output/search_results_and_answer/UnansweredQuestions/dataset_docs_public.json
```
</details>

<details>
<summary><b>Bad input</b>: a clear message, never a traceback</summary>

```bash
$ uv run python -m src search "" --k 3
Error: the query is empty
$ uv run python -m src search "lora" --k 0
Error: k must be a whole number of at least 1, got 0
$ uv run python -m src search_dataset --dataset_path nope.json --save_directory out
Error: file not found: nope.json
$ uv run python -m src search_dataset --dataset_path broken.json --save_directory out
Error: Expecting value: line 2 column 1 (char 20)
$ uv run python -m src search_dataset --dataset_path wrong_shape.json --save_directory out
Error: 1 validation error for RagDataset
rag_questions
  Field required ...
$ uv run python -m src index --max_chunk_size 5000
Error: max_chunk_size must be at most 2000 (the moulinette limit), got 5000
$ uv run python -m src search "lora" --index_directory empty_folder
Error: file not found: empty_folder/index.pkl
$ uv run python -m src answer_dataset ...   # then Ctrl+C
Interrupted.
$ uv run python -m src search "qwzx blorp" --k 3
No results found.
{ "search_results": [ { ..., "retrieved_sources": [] } ], "k": 3 }
$ uv run python -m src answer "What is the recipe for chocolate cake?"
{ "search_results": [ { ..., "answer": "I don't know based on the provided sources." } ], "k": 10 }
```
</details>

---

## System architecture

```mermaid
flowchart LR
    raw["data/raw<br/>1969 files"] -->|chunk| chunks["18153 chunks"]
    chunks -->|tokenize + BM25| index[("index.pkl")]
    question(["question"]) --> retrieve["retrieve<br/>top-k"]
    index --> retrieve
    retrieve -->|sources| grader["evaluate /<br/>moulinette"]
    retrieve -->|chunk texts| prompt["prompt"]
    prompt --> qwen["Qwen3-0.6B"]
    qwen --> answer(["answer"])
```

| File | Role |
|---|---|
| `__main__.py` | CLI (Python Fire): the 6 commands, input checks, one error handler |
| `models.py` | the Pydantic models exchanged between stages |
| `chunking.py` | the two chunking strategies |
| `indexing.py` | file discovery, tokenizer, BM25 index, save/load |
| `retrieval.py` | question → top-k sources |
| `generation.py` | Qwen loading, prompt, answer |
| `evaluation.py` | recall@k |

A chunk is stored only as an address (`MinimalSource`: file path + first and
last character index); its text is read back with `text[first:last]`.
Pydantic validates every JSON file read and written.

---

## Chunking strategy

Only `.py`, `.md` and `.txt` files are indexed (1969 of 2874): every source
in the reference datasets is one of these types.

| File type | A new chunk starts at | So each chunk is |
|---|---|---|
| Markdown / text | every heading line (`#`) | one section, one topic |
| Python | every top-level `def`, `async def`, `class` | one function or class (methods stay with their class) |

Any section longer than `--max_chunk_size` (default and maximum 2000) is then
cut into pieces of at most that size.

Indexes follow Python slice rules (`first` included, `last` excluded). Lines
are read with `splitlines(keepends=True)`, so positions match the original
file exactly: on the whole corpus, gluing a file's chunks back gives the
original file.

---

## Retrieval method

**BM25** (`BM25Okapi` from `rank-bm25`) scores every chunk for the question:

- matching words add points, with diminishing returns for repeated words;
- rare words (`lora`) count much more than common ones (`the`);
- long chunks are not favoured just for their length.

BM25 was chosen over TF-IDF for those last two corrections.

**Tokenizer:** lowercase letters and digits, with code names split so they
match normal questions: `load_lora_adapter` → `load lora adapter`,
`FusedBatchedMoE` → `fused batched mo e`. Chunks and questions use the same
tokenizer.

**Ranking:** sort by score, keep the top k, drop chunks with score 0 (no word
in common), so a nonsense question returns no results.

---

## Answer generation

- `Qwen/Qwen3-0.6B` with `transformers`, thinking mode off, greedy decoding
  (same question, same answer), on NVIDIA GPU, Apple GPU or CPU.
- **Prompt:** the retrieved chunks, best first, each with its file path, then
  the question, up to 8000 characters (about 2000 tokens, the token budget).
- **Against hallucination:** a system message says to use only the context
  and otherwise reply "I don't know based on the provided sources."

---

## Performance analysis

Public datasets (100 docs, 99 code questions), k = 10, our `evaluate`:

| Version | Docs R@1 | R@3 | **R@5** | R@10 | Code R@1 | R@3 | **R@5** | R@10 |
|---|---|---|---|---|---|---|---|---|
| Baseline (`\w+` tokenizer) | 0.620 | 0.800 | **0.840** | 0.880 | 0.323 | 0.475 | **0.525** | 0.616 |
| Final (code names split) | 0.560 | 0.730 | **0.840** | 0.840 | 0.384 | 0.576 | **0.677** | 0.737 |
| Required | | | 0.80 | | | | 0.50 | |

| `--max_chunk_size` | Chunks | Docs R@5 | Code R@5 |
|---|---|---|---|
| 500 | 46744 | 0.800 | 0.525 |
| 1000 | 27157 | 0.800 | 0.606 |
| 1500 | 21008 | 0.820 | 0.677 |
| **2000** (default) | 18153 | **0.840** | **0.677** |

Bigger chunks keep more context and more words to match, so recall goes up;
very small chunks lose context.

| Task (fresh clone, MacBook) | Limit | Measured |
|---|---|---|
| Index the whole corpus | 5 min | 37 s (2-10 s when cached) |
| Search 199 questions | 90 s for 200 | 31 s |
| Answer 100 questions | none | about 4.5 min on Apple GPU, 30-40 s per question on CPU |

---

## How it was verified

| Part | Check |
|---|---|
| `chunking.py` | on all 1969 files, chunks glue back into the original file; longest chunk 2000 |
| `retrieval.py` | the LoRA question returns `lora.md 4695-6100` first (reference `4695-6098`) |
| `evaluation.py` | hand-checked IoU cases; scores above on the public datasets |
| `generation.py` | correct LoRA answer; off-topic question → "I don't know" |
| `__main__.py` | empty query, bad `k`, chunk size > 2000, missing or broken files, Ctrl+C → one-line message |
| Whole project | fresh `git clone` → `make install` → `make lint` → `index` → `search_dataset` → `evaluate` |

---

## Design decisions

- **Few files, plain functions:** one file per stage; the only classes are
  the subject's Pydantic models.
- **Chunks are addresses, not text:** what is indexed is exactly what is sent
  to the grader.
- **One `pickle` file** keeps chunks and BM25 together and in the same order
  (about 14 MB, loads in about 0.15 s).
- **Exact paths:** taken from the file system and never changed.
- **No hard-coded paths:** every input and output folder is a CLI option.
- **Same output models everywhere:** single-question commands print the same
  models as the dataset commands.
- **Errors in one place:** input checks raise `ValueError`; one `try/except`
  around the CLI prints `Error: ...`.

---

## Challenges faced

| Challenge | Solution |
|---|---|
| Questions say "fused batched MoE", code says `FusedBatchedMoE` | split code names in the tokenizer: code R@5 0.525 → 0.677 |
| Docs recall stuck at 0.840 | 6 ideas measured, none helped (file path words 0.810, line-break cuts 0.830, both 0.800, merging small sections 0.790, other BM25 settings 0.780-0.830, removing common words 0.810); remaining misses use different words than the question |
| Exact character indexes | keep line endings when counting (`keepends=True`), verified on every file |
| The model invented an answer to an off-topic question | rules moved to a system message, with an explicit "I don't know" |
| About 40 s per answer on CPU | use the Apple GPU when available: about 1.5 s |
| `flake8 .` and `mypy .` checked `.venv` and `data/` | excluded in `.flake8` and `[tool.mypy]` |

---

## Resources

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks* (2020): https://arxiv.org/abs/2005.11401
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and
  Beyond* (2009)
- Manning, Raghavan & Schütze, *Introduction to Information Retrieval*,
  chapter 6 (TF-IDF): https://nlp.stanford.edu/IR-book/
- rank-bm25: https://github.com/dorianbrown/rank_bm25
- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Pydantic: https://docs.pydantic.dev
- Python Fire: https://github.com/google/python-fire

### AI usage

I used Claude (Anthropic) as a mentor: to explain the concepts (RAG,
chunking, BM25, recall@k), to suggest code for small steps, to help debug
errors, to run the recall and speed experiments, and to draft this README.
I tested, reviewed and understood every step, and I can explain and modify
all of the code myself.
