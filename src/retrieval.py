"""Find the chunks that best match a question."""

from typing import List

from rank_bm25 import BM25Okapi

from src.indexing import tokenize
from src.models import MinimalSource


def retrieve(query: str, chunks: List[MinimalSource], bm25: BM25Okapi,
             k: int) -> List[MinimalSource]:
    """Return the k chunks with the highest BM25 score for the query.

    Args:
        query: The question.
        chunks: All chunks of the index.
        bm25: The BM25 index built from those chunks.
        k: Number of chunks to return.

    Returns:
        The best k chunks, best first. Chunks that share no word with the
        query (score 0) are left out, so the list can be shorter than k.
    """
    scores = bm25.get_scores(tokenize(query))
    ranking = sorted(range(len(chunks)), key=lambda i: scores[i],
                     reverse=True)
    return [chunks[i] for i in ranking[:k] if scores[i] > 0]
