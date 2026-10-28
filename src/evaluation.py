"""Measure retrieval quality with recall@k."""

from typing import Dict, List

from src.models import (AnsweredQuestion, MinimalSource, RagDataset,
                        StudentSearchResults)

MIN_OVERLAP = 0.05


def overlap(a: MinimalSource, b: MinimalSource) -> float:
    """Return how much two sources overlap, from 0.0 (not at all) to 1.0.

    This is the intersection over union (IoU) of the two character ranges.

    Args:
        a: First source.
        b: Second source.

    Returns:
        0.0 if the sources are in different files or do not touch.
    """
    if a.file_path != b.file_path:
        return 0.0
    intersection = (min(a.last_character_index, b.last_character_index)
                    - max(a.first_character_index, b.first_character_index))
    if intersection <= 0:
        return 0.0
    union = (max(a.last_character_index, b.last_character_index)
             - min(a.first_character_index, b.first_character_index))
    return intersection / union


def recall_at_k(results: StudentSearchResults, dataset: RagDataset,
                k: int) -> float:
    """Return the average share of correct sources found in the top k.

    Args:
        results: Our search results.
        dataset: The ground truth, with the correct sources.
        k: Number of retrieved sources to look at per question.

    Returns:
        The recall, from 0.0 to 1.0.
    """
    retrieved: Dict[str, List[MinimalSource]] = {
        result.question_id: result.retrieved_sources
        for result in results.search_results
    }
    scores: List[float] = []
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion) or not question.sources:
            continue
        top_k = retrieved.get(question.question_id, [])[:k]
        found = 0
        for correct in question.sources:
            if any(overlap(correct, source) >= MIN_OVERLAP
                   for source in top_k):
                found += 1
        scores.append(found / len(question.sources))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
