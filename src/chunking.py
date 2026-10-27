
"""Cut corpus files into chunks of at most max_chunk_size characters."""

from typing import List

from src.models import MinimalSource


def chunk_markdown(text: str, file_path: str,
                   max_chunk_size: int) -> List[MinimalSource]:
    """Cut a Markdown or text file into chunks, one section per heading.

    Args:
        text: Full content of the file.
        file_path: Path of the file, stored in every chunk.
        max_chunk_size: Maximum number of characters in one chunk.

    Returns:
        The chunks, as character ranges in text.
    """
    # 1. Find where each section starts: at 0 and at every heading line.
    starts = [0]
    position = 0
    for line in text.splitlines(keepends=True):
        if line.startswith("#") and position > 0:
            starts.append(position)
        position += len(line)
    ends = starts[1:] + [len(text)]

    # 2. Cut each section into pieces of at most max_chunk_size.
    chunks: List[MinimalSource] = []
    for start, end in zip(starts, ends):
        for piece_start in range(start, end, max_chunk_size):
            piece_end = min(piece_start + max_chunk_size, end)
            chunks.append(MinimalSource(
                file_path=file_path,
                first_character_index=piece_start,
                last_character_index=piece_end,
            ))
    return chunks
