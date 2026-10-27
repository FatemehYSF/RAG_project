"""Cut corpus files into chunks of at most max_chunk_size characters."""

from typing import List

from src.models import MinimalSource


def cut_sections(starts: List[int], text_length: int, file_path: str,
                 max_chunk_size: int) -> List[MinimalSource]:
    """Turn section start positions into chunks of at most max_chunk_size.

    Args:
        starts: Position where each section starts, the first one is 0.
        text_length: Number of characters in the file.
        file_path: Path of the file, stored in every chunk.
        max_chunk_size: Maximum number of characters in one chunk.

    Returns:
        The chunks, as character ranges in the file.
    """
    ends = starts[1:] + [text_length]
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
    starts = [0]
    position = 0
    for line in text.splitlines(keepends=True):
        if line.startswith("#") and position > 0:
            starts.append(position)
        position += len(line)
    return cut_sections(starts, len(text), file_path, max_chunk_size)


def chunk_python(text: str, file_path: str,
                 max_chunk_size: int) -> List[MinimalSource]:
    """Cut a Python file into chunks, one per top-level function or class.

    Args:
        text: Full content of the file.
        file_path: Path of the file, stored in every chunk.
        max_chunk_size: Maximum number of characters in one chunk.

    Returns:
        The chunks, as character ranges in text.
    """
    starts = [0]
    position = 0
    for line in text.splitlines(keepends=True):
        if line.startswith(("def ", "async def ", "class ")) and position > 0:
            starts.append(position)
        position += len(line)
    return cut_sections(starts, len(text), file_path, max_chunk_size)
