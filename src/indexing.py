"""Find the corpus files and build the search index."""

import re
from pathlib import Path
from typing import List

EXTENSIONS = (".py", ".md", ".txt")


def find_corpus_files(raw_directory: str = "data/raw") -> List[str]:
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
    """Split text into lowercase words.

    Args:
        text: Any text: a question or a chunk.

    Returns:
        The list of words, like ["load", "lora", "adapter"].
    """
    return re.findall(r"\w+", text.lower())
