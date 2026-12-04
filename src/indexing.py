"""Find the corpus files and build the search index."""

import pickle
import re
from pathlib import Path
from typing import List, Tuple

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.chunking import chunk_markdown, chunk_python
from src.models import MinimalSource

EXTENSIONS = (".py", ".md", ".txt")
INDEX_FILE_NAME = "index.pkl"


def find_corpus_files(raw_directory: str) -> List[str]:
    """Return the paths of all .py, .md and .txt files in raw_directory.

    Args:
        raw_directory: Folder that contains the corpus.

    Returns:
        Sorted list of paths, like "data/raw/vllm-0.10.1/README.md".
    """
    paths: List[str] = []
    for path in Path(raw_directory).rglob("*"):
        if path.is_file() and path.suffix in EXTENSIONS:
            paths.append(str(path))
    return sorted(paths)


def tokenize(text: str) -> List[str]:
    """Split text into lowercase words, also splitting code names.

    load_lora_adapter becomes load, lora, adapter and FusedBatchedMoE
    becomes fused, batched, mo, e.

    Args:
        text: Any text: a question or a chunk.

    Returns:
        The list of words, like ["load", "lora", "adapter"].
    """
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(max_chunk_size: int,
                raw_directory: str) -> Tuple[List[MinimalSource], BM25Okapi]:
    """Chunk every corpus file and build a BM25 index over the chunks.

    Args:
        max_chunk_size: Maximum number of characters in one chunk.
        raw_directory: Folder that contains the corpus.

    Returns:
        The list of chunks and the BM25 index. Chunk number i in the list
        is document number i in the index.
    """
    chunks: List[MinimalSource] = []
    tokenized_chunks: List[List[str]] = []
    for path in tqdm(find_corpus_files(raw_directory), desc="Indexing"):
        name_words = tokenize(Path(path).stem)
        with open(path, encoding="utf-8") as file:
            text = file.read()
        if path.endswith(".py"):
            file_chunks = chunk_python(text, path, max_chunk_size)
        else:
            file_chunks = chunk_markdown(text, path, max_chunk_size)
        for chunk in file_chunks:
            chunk_text = text[chunk.first_character_index:
                              chunk.last_character_index]
            chunks.append(chunk)
            tokenized_chunks.append(tokenize(chunk_text) + name_words)
    if not chunks:
        raise ValueError(
            f"no .py, .md or .txt files found in {raw_directory}")
    return chunks, BM25Okapi(tokenized_chunks)


def save_index(chunks: List[MinimalSource], bm25: BM25Okapi,
               index_directory: str) -> None:
    """Save the chunks and the BM25 index to index_directory/index.pkl.

    Args:
        chunks: The list of chunks.
        bm25: The BM25 index built from those chunks.
        index_directory: Folder where the index is saved.
    """
    Path(index_directory).mkdir(parents=True, exist_ok=True)
    with open(Path(index_directory) / INDEX_FILE_NAME, "wb") as file:
        pickle.dump({"chunks": chunks, "bm25": bm25}, file)


def load_index(
    index_directory: str,
) -> Tuple[List[MinimalSource], BM25Okapi]:
    """Load the chunks and the BM25 index saved by save_index.

    Args:
        index_directory: Folder where the index was saved.

    Returns:
        The list of chunks and the BM25 index.
    """
    with open(Path(index_directory) / INDEX_FILE_NAME, "rb") as file:
        data = pickle.load(file)
    return data["chunks"], data["bm25"]
