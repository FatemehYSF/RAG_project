"""Command-line interface for the RAG project.

Run with: uv run python -m src <command> [options]
"""

import json
from pathlib import Path
from typing import List

import fire
from tqdm import tqdm

from src.evaluation import recall_at_k
from src.indexing import build_index, load_index, save_index
from src.models import MinimalSearchResults, RagDataset, StudentSearchResults
from src.retrieval import retrieve

Replace that whole block with:
import json
import uuid
from pathlib import Path
from typing import List

import fire
from tqdm import tqdm

from src.evaluation import recall_at_k
from src.generation import build_prompt, generate, load_model
from src.indexing import build_index, load_index, save_index
from src.models import (MinimalAnswer, MinimalSearchResults, RagDataset,
                        StudentSearchResults)
from src.retrieval import retrieve

def index(max_chunk_size: int = 2000) -> None:
    """Chunk the corpus in data/raw/ and save the index in data/processed/.

    Args:
        max_chunk_size: Maximum number of characters in one chunk.
    """
    chunks, bm25 = build_index(max_chunk_size)
    save_index(chunks, bm25)
    print(f"Indexed {len(chunks)} chunks")
    print("Ingestion complete! Indices saved under data/processed/")


def search(query: str, k: int = 10) -> None:
    """Print the top-k sources for a single question.

    Args:
        query: The question to search for.
        k: Number of sources to return.
    """
    chunks, bm25 = load_index()
    sources = retrieve(query, chunks, bm25, k)
    for number, source in enumerate(sources, start=1):
        print(f"{number}. {source.file_path} "
              f"{source.first_character_index} -> "
              f"{source.last_character_index}")


def search_dataset(dataset_path: str, save_directory: str,
                   k: int = 10) -> None:
    """Search every question of a dataset and save the results as JSON.

    Args:
        dataset_path: Path to a JSON dataset of questions.
        save_directory: Directory where the results file is written.
        k: Number of sources to return per question.
    """
    with open(dataset_path, encoding="utf-8") as file:
        dataset = RagDataset.model_validate(json.load(file))
    print(f"Loaded {len(dataset.rag_questions)} questions")

    chunks, bm25 = load_index()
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


def answer(query: str, k: int = 10) -> None:
    """Answer a single question using the retrieved sources.

    Args:
        query: The question to answer.
        k: Number of sources given to the model.
    """
    print(f"answer called with query={query!r}, k={k}")


def answer_dataset(student_search_results_path: str,
                   save_directory: str) -> None:
    """Generate answers for every question of a search results file.

    Args:
        student_search_results_path: Path to a search_dataset output file.
        save_directory: Directory where the answers file is written.
    """
    print("answer_dataset called with "
          f"student_search_results_path={student_search_results_path!r}, "
          f"save_directory={save_directory!r}")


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
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "answer": answer,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate,
    })
