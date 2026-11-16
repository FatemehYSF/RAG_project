*This project has been created as part of the 42 curriculum by fyousefi*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about
the [vLLM](https://github.com/vllm-project/vllm) 0.10.1 codebase.

A small language model (Qwen/Qwen3-0.6B) does not know vLLM, and if asked
directly it invents answers. This project gives it the right information at
answer time instead:

1. **Indexing**: the vLLM Python, Markdown and text files are cut into chunks
   and stored in a BM25 search index.
2. **Retrieval**: for a question, the index returns the top-k most relevant
   chunks, as source locations (file path + character range).
3. **Augmenting**: the text of those chunks is placed in the model's prompt.
4. **Generating**: Qwen answers using only that context.

Retrieval quality is measured with recall@k against reference datasets.

## Instructions

### Requirements

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 by itself)
- A few GB of free disk space (PyTorch + the Qwen model, about 1.2 GB,
  downloaded on the first `answer` run)

### Installation

```bash
make install        # runs: uv sync
```

### Data layout

The data is not in the repository. Place it like this:

```
data/raw/vllm-0.10.1/...                  # the vLLM repository (corpus)
data/datasets/UnansweredQuestions/*.json  # questions
data/datasets/AnsweredQuestions/*.json    # questions + correct sources
```

For example, from the provided archives:

```bash
mkdir -p data/raw data/datasets
unzip -q vllm-0.10.1.zip -d data/raw
unzip -q datasets_public.zip -d data/tmp
mv data/tmp/datasets_public/public/* data/datasets/ && rm -rf data/tmp
```

### Commands

Every command runs as `uv run python -m src <command> [options]`:

| Command | What it does |
|---|---|
| `index [--max_chunk_size 2000]` | Chunk `data/raw/` and save the index to `data/processed/index.pkl` |
| `search <query> [--k 10]` | Print the top-k sources for one question (a `StudentSearchResults` JSON) |
| `search_dataset --dataset_path P --save_directory D [--k 10]` | Search every question of a dataset, write a `StudentSearchResults` JSON file to `D/<dataset file name>` |
| `answer <query> [--k 10]` | Retrieve sources and answer one question with Qwen (prints a `StudentSearchResultsAndAnswer` JSON) |
| `answer_dataset --student_search_results_path P --save_directory D` | Answer every question of a `search_dataset` output, write a `StudentSearchResultsAndAnswer` JSON file |
| `evaluate --student_search_results_path P --dataset_path P` | Print our own Recall@1/3/5/10 against an AnsweredQuestions dataset |

The corpus and index folders can also be changed: `index` takes
`--raw_directory` (default `data/raw`) and `--index_directory` (default
`data/processed`); `search`, `search_dataset` and `answer` take
`--index_directory`.

### Makefile

| Rule | Runs |
|---|---|
| `make install` | `uv sync` |
| `make run [ARGS='search "lora" --k 5']` | `uv run python -m src $(ARGS)` (default: `index`) |
| `make debug [ARGS=...]` | the same, inside `pdb` |
| `make lint` | `flake8 .` and `mypy .` with the required flags |
| `make clean` | removes `__pycache__` and `.mypy_cache` |

## Example usage

```bash
$ uv run python -m src index
Indexing: 100%|██████████| 1969/1969 [00:02<00:00, ...]
Indexed 18153 chunks
Ingestion complete! Indices saved under data/processed/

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

$ uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 --save_directory data/output/search_results/UnansweredQuestions
Loaded 100 questions
Searching: 100%|██████████| 100/100 [00:03<00:00, ...]
Saved student_search_results to data/output/search_results/UnansweredQuestions/dataset_docs_public.json

$ uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
Recall@1: 0.560
Recall@3: 0.730
Recall@5: 0.840
Recall@10: 0.840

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
Answering: 100%|██████████| 100/100 [...]
Saved student_search_results_and_answer to data/output/search_results_and_answer/UnansweredQuestions/dataset_docs_public.json
```

Bad inputs give a short message instead of a traceback, for example:

```bash
$ uv run python -m src search "" --k 3
Error: the query is empty
$ uv run python -m src search "lora" --k 0
Error: k must be a whole number of at least 1, got 0
$ uv run python -m src search_dataset --dataset_path nope.json --save_directory out
Error: file not found: nope.json
```

## System architecture

```
src/
├── __main__.py    CLI (Python Fire): the 6 commands, input checks, error handling
├── models.py      Pydantic models exchanged between the stages
├── chunking.py    the two chunking strategies (Python, Markdown/text)
├── indexing.py    file discovery, tokenizer, BM25 index, save/load
├── retrieval.py   question -> top-k sources
├── generation.py  Qwen loading, prompt building, answer generation
└── evaluation.py  recall@k
```

```
index:   data/raw/ --find_corpus_files--> 1969 files --chunk_python / chunk_markdown-->
         18153 chunks --tokenize--> word lists --BM25Okapi--> data/processed/index.pkl

search:  question --tokenize--> BM25 scores for every chunk --sort, keep k--> sources

answer:  sources --read_source--> chunk texts --build_prompt--> prompt --Qwen--> answer
```

- A chunk is stored only as a `MinimalSource` (file path + first and last
  character index); its text is read back with `text[first:last]` when needed.
- `__main__.py` only reads options, calls the other modules and prints or
  saves the result. One `try/except` around `fire.Fire(...)` turns any error
  into a one-line `Error: ...` message (exit code 1).
- Pydantic validates every JSON file read (`RagDataset`,
  `StudentSearchResults`) and written (`StudentSearchResults`,
  `StudentSearchResultsAndAnswer`).

## Chunking strategy

Only `.py`, `.md` and `.txt` files are indexed (1969 of the 2874 corpus
files): every source in the reference datasets is one of these types.

- **Markdown / text**: a new chunk starts at every heading line (`#`), so
  each chunk is one section about one topic.
- **Python**: a new chunk starts at every top-level `def`, `async def` or
  `class` line, so each chunk is one function or class (methods stay with
  their class).
- Both strategies then cut any section longer than `--max_chunk_size`
  (default 2000) into pieces of at most that size, so no source ever exceeds
  the 2000-character limit.

Character indexes follow Python slice rules (`first` included, `last`
excluded). Files are read line by line with `splitlines(keepends=True)`, so
the positions match the original file exactly. This was checked on the
whole corpus: putting all chunks of a file back together gives the original
file, with no gap and no overlap.

## Retrieval method

**BM25** (library `rank-bm25`, `BM25Okapi`). Each chunk gets a score for the
question:

- more matching words give a higher score, but repeating a word many times
  gives less and less extra score;
- rare words (like `lora`) count much more than common ones (like `the`);
- long chunks do not win just because they contain more words.

BM25 was chosen over TF-IDF for these last two corrections: chunk lengths
vary a lot, and code repeats the same names many times.

**Tokenizer**: lowercase words made of letters and digits. Code names are
split into their parts, so a question can match them:
`load_lora_adapter` -> `load`, `lora`, `adapter`;
`FusedBatchedMoE` -> `fused`, `batched`, `mo`, `e`.
The same tokenizer is used for chunks and questions.

**Ranking**: chunks are sorted by score and the first k are returned.
Chunks with a score of 0 (no word in common with the question) are left out,
so a nonsense question returns no results.

## Answer generation

- Model: `Qwen/Qwen3-0.6B` with Hugging Face `transformers`, thinking mode
  off, greedy decoding (the same question always gives the same answer).
- Device: NVIDIA GPU if available, else Apple GPU (`mps`), else CPU.
- **Prompt**: the retrieved chunks, best first, each with its file path,
  then the question. Chunks are added until 8000 characters (about 2000
  tokens), to stay within the model's token budget.
- **Against hallucination**, a system message tells the model to use only
  the context and, if the answer is not there, to reply exactly
  "I don't know based on the provided sources."

## Performance analysis

Measured on the public datasets (100 docs questions, 99 code questions),
k = 10, with our `evaluate` command:

| Version | Docs R@1 | R@3 | **R@5** | R@10 | Code R@1 | R@3 | **R@5** | R@10 |
|---|---|---|---|---|---|---|---|---|
| First baseline (`\w+` tokenizer) | 0.620 | 0.800 | **0.840** | 0.880 | 0.323 | 0.475 | **0.525** | 0.616 |
| Final (code names split) | 0.560 | 0.730 | **0.840** | 0.840 | 0.384 | 0.576 | **0.677** | 0.737 |
| Required | | | 0.80 | | | | 0.50 | |

Effect of `--max_chunk_size` (final version):

| Max chunk size | Chunks | Docs R@5 | Code R@5 |
|---|---|---|---|
| 500 | 46744 | 0.800 | 0.525 |
| 1000 | 27157 | 0.800 | 0.606 |
| 1500 | 21008 | 0.820 | 0.677 |
| 2000 (default) | 18153 | 0.840 | 0.677 |

Bigger chunks give better recall: they keep more context and more words for
BM25 to match, and are more likely to overlap the reference range. Very
small chunks lose context.

Speed (fresh clone, MacBook):

| Task | Limit | Measured |
|---|---|---|
| Index the whole corpus | 5 min | 37 s (2-10 s when files are cached) |
| Search 199 questions | 90 s for 200 | 31 s |
| Answer 100 questions | none | about 4.5 min on Apple GPU; about 30-40 s per question on CPU |

## Design decisions

- **Few files, plain functions**: one file per pipeline stage; only the
  Pydantic models are classes.
- **Chunks are addresses, not text**: the index stores `MinimalSource`
  objects, so the exact path and character range sent to the grader are the
  ones used to build the index.
- **One index file with `pickle`**: chunks and BM25 are saved together in
  `data/processed/index.pkl` (about 14 MB, loads in about 0.15 s), so they
  always stay in the same order.
- **Exact file paths**: paths come straight from the file system
  (`data/raw/vllm-0.10.1/...`) and are never changed.
- **No hard-coded input/output paths**: dataset, results and save
  directories are required CLI arguments; the corpus and index folders are
  CLI options with the subject's defaults (`data/raw`, `data/processed`).
  Output files keep the input file name inside `--save_directory`.
- **Same output models everywhere**: the single-question commands print the
  same Pydantic models as the dataset commands (`StudentSearchResults`,
  `StudentSearchResultsAndAnswer`), with one question.
- **Errors handled in one place**: input checks raise `ValueError`, and one
  `try/except` around the CLI prints `Error: ...` instead of a traceback.

## Challenges faced

- **Questions and code use different words.** A question says "fused batched
  MoE" while the code says `fused_batched_moe` or `FusedBatchedMoE`. Splitting
  code names in the tokenizer raised code Recall@5 from 0.525 to 0.677.
- **Docs recall did not go above 0.840.** Six other ideas were measured and
  none helped docs Recall@5 (results with docs / code Recall@5): adding file
  path words (0.810 / 0.778), cutting long sections at line breaks
  (0.830 / 0.687), both (0.800 / 0.768), merging small sections
  (0.790 / 0.576), other BM25 settings (0.780-0.830), removing common words
  (0.810 / 0.677). Most remaining misses are questions whose answer uses
  different words than the question, which word matching cannot find.
- **Exact character indexes.** Counting positions line by line only works if
  line endings are kept (`keepends=True`); this was verified on every file.
- **The model invented answers** to off-topic questions (for example a cake
  recipe) when the rules were only in the user message. Moving them to a
  system message, with an explicit "I don't know" answer, fixed it.
- **Slow generation on CPU** (about 40 s per answer). Using the Apple GPU
  when available brought it to about 1.5 s.
- **Linting the whole folder**: `flake8 .` and `mypy .` also checked `.venv`
  and the vLLM files in `data/`; they are excluded in `.flake8` and
  `[tool.mypy]`.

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
- uv: https://docs.astral.sh/uv/

### AI usage

| Task | Parts of the project | How AI was used |
|---|---|---|
| Understanding the topic | whole project | Explained RAG, chunking, BM25 vs TF-IDF, recall@k and IoU, Pydantic, Python Fire and prompting |
| Planning | architecture, roadmap | Proposed the file structure and the order of the milestones |
| Writing code | all files in `src/`, `Makefile`, `pyproject.toml` | Proposed the code for each small step, after testing it. I added most of it myself, ran it and committed it. Some fixes were applied by the AI at my request (Makefile tabs, imports, edge-case handling, configurable paths) |
| Debugging | lint errors, Makefile, git | Explained each error and suggested the smallest fix |
| Experiments | tokenizer, chunk size, BM25 settings | Ran the recall and speed measurements reported in this README and helped me interpret them |
| Checking the subject | whole project | Compared the project with the subject and pointed out missing requirements (hard-coded paths, chunk size limit, Ctrl+C) |
| Documentation | `README.md` | Wrote a first draft from the measured results, which I reviewed and edited |

I did not use AI for: running the official moulinette evaluation, and
committing or pushing to the repository.

Every part of the code was explained to me, and I can explain and modify
it myself.
