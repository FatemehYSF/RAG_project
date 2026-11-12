"""Command-line interface for the RAG project.

Run with: uv run python -m src <command> [options]
"""

import json
import sys
import uuid
from pathlib import Path
from typing import List

import fire
from tqdm import tqdm

from src.evaluation import recall_at_k
from src.generation import build_prompt, generate, load_model
from src.indexing import build_index, load_index, save_index
from src.models import (MinimalAnswer, MinimalSearchResults, RagDataset,
                        StudentSearchResults, StudentSearchResultsAndAnswer)
from src.retrieval import retrieve

MAX_CHUNK_SIZE = 2000


def check_positive(value: int, name: str) -> int:
    """Return value if it is a whole number of at least 1.

    Args:
        value: The value given on the command line.
        name: Name of the option, used in the error message.

    Returns:
        The value, unchanged.

    Raises:
        ValueError: If value is not a whole number of at least 1.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, "
                         f"got {value!r}")
    return value


def check_query(query: str) -> str:
    """Return the query as text, if it is not empty.

    Args:
        query: The question given on the command line.

    Returns:
        The query as a string.

    Raises:
        ValueError: If the query is empty.
    """
    query = str(query)
    if not query.strip():
        raise ValueError("the query is empty")
    return query


def index(max_chunk_size: int = MAX_CHUNK_SIZE,
          raw_directory: str = "data/raw",
          index_directory: str = "data/processed") -> None:
    """Chunk the corpus and save the index.

    Args:
        max_chunk_size: Maximum number of characters in one chunk, at most
            2000 (longer sources are rejected by the moulinette).
        raw_directory: Folder that contains the corpus.
        index_directory: Folder where the index is saved.
    """
    max_chunk_size = check_positive(max_chunk_size, "max_chunk_size")
    if max_chunk_size > MAX_CHUNK_SIZE:
        raise ValueError(f"max_chunk_size must be at most {MAX_CHUNK_SIZE} "
                         f"(the moulinette limit), got {max_chunk_size}")
    chunks, bm25 = build_index(max_chunk_size, raw_directory)
    save_index(chunks, bm25, index_directory)
    print(f"Indexed {len(chunks)} chunks")
    print(f"Ingestion complete! Indices saved under {index_directory}/")


def search(query: str, k: int = 10,
           index_directory: str = "data/processed") -> None:
    """Print the top-k sources for a single question, as JSON.

    Args:
        query: The question to search for.
        k: Number of sources to return.
        index_directory: Folder where the index was saved.
    """
    query = check_query(query)
    k = check_positive(k, "k")
    chunks, bm25 = load_index(index_directory)
    sources = retrieve(query, chunks, bm25, k)
    if not sources:
        print("No results found.", file=sys.stderr)
    result = MinimalSearchResults(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=sources,
    )
    output = StudentSearchResults(search_results=[result], k=k)
    print(output.model_dump_json(indent=2))


def search_dataset(dataset_path: str, save_directory: str, k: int = 10,
                   index_directory: str = "data/processed") -> None:
    """Search every question of a dataset and save the results as JSON.

    Args:
        dataset_path: Path to a JSON dataset of questions.
        save_directory: Directory where the results file is written.
        k: Number of sources to return per question.
        index_directory: Folder where the index was saved.
    """
    k = check_positive(k, "k")
    with open(dataset_path, encoding="utf-8") as file:
        dataset = RagDataset.model_validate(json.load(file))
    print(f"Loaded {len(dataset.rag_questions)} questions")

    chunks, bm25 = load_index(index_directory)
    results: List[MinimalSearchResults] = []
    for question in tqdm(dataset.rag_questions, desc="Searching"):
        sources = retrieve(question.question, chunks, bm25, k)
        results.append(MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
        ))
    output = StudentSearchResults(search_results=results, k=k)

    output_path = Path(save_directory) / Path(dataset_path).name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results to {output_path}")


def answer(query: str, k: int = 10,
           index_directory: str = "data/processed") -> None:
    """Answer a single question using the retrieved sources, as JSON.

    Args:
        query: The question to answer.
        k: Number of sources given to the model.
        index_directory: Folder where the index was saved.
    """
    query = check_query(query)
    k = check_positive(k, "k")
    chunks, bm25 = load_index(index_directory)
    sources = retrieve(query, chunks, bm25, k)
    tokenizer, model = load_model()
    result = MinimalAnswer(
        question_id=str(uuid.uuid4()),
        question=query,
        retrieved_sources=sources,
        answer=generate(build_prompt(query, sources), tokenizer, model),
    )
    output = StudentSearchResultsAndAnswer(search_results=[result], k=k)
    print(output.model_dump_json(indent=2))


def answer_dataset(student_search_results_path: str,
                   save_directory: str) -> None:
    """Generate answers for every question of a search results file.

    Args:
        student_search_results_path: Path to a search_dataset output file.
        save_directory: Directory where the answers file is written.
    """
    with open(student_search_results_path, encoding="utf-8") as file:
        search_results = StudentSearchResults.model_validate(json.load(file))
    print(f"Loaded {len(search_results.search_results)} questions")

    tokenizer, model = load_model()
    answers: List[MinimalAnswer] = []
    for result in tqdm(search_results.search_results, desc="Answering"):
        prompt = build_prompt(result.question, result.retrieved_sources)
        answers.append(MinimalAnswer(
            question_id=result.question_id,
            question=result.question,
            retrieved_sources=result.retrieved_sources,
            answer=generate(prompt, tokenizer, model),
        ))
    output = StudentSearchResultsAndAnswer(search_results=answers,
                                           k=search_results.k)

    output_path = Path(save_directory) / Path(student_search_results_path).name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results_and_answer to {output_path}")


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    """Report recall@k of search results against a ground-truth dataset.

    Args:
        student_search_results_path: Path to a search_dataset output file.
        dataset_path: Path to an AnsweredQuestions dataset.
    """
    with open(student_search_results_path, encoding="utf-8") as file:
        results = StudentSearchResults.model_validate(json.load(file))
    with open(dataset_path, encoding="utf-8") as file:
        dataset = RagDataset.model_validate(json.load(file))

    for k in (1, 3, 5, 10):
        print(f"Recall@{k}: {recall_at_k(results, dataset, k):.3f}")


if __name__ == "__main__":
    try:
        fire.Fire({
            "index": index,
            "search": search,
            "search_dataset": search_dataset,
            "answer": answer,
            "answer_dataset": answer_dataset,
            "evaluate": evaluate,
        })
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)
    except FileNotFoundError as error:
        print(f"Error: file not found: {error.filename}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
