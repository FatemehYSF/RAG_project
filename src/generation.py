"""Generate answers with the Qwen language model."""

from typing import Any, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_CHARACTERS = 8000
SYSTEM_MESSAGE = (
    "You answer questions about the vLLM codebase using only the provided "
    "context. If the context does not contain the answer, reply exactly: "
    "\"I don't know based on the provided sources.\""
)


def pick_device() -> str:
    """Return the fastest device available: an NVIDIA GPU, a Mac GPU or CPU.

    Returns:
        "cuda", "mps" or "cpu".
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name: str = MODEL_NAME) -> Tuple[Any, Any]:
    """Load the tokenizer and the model.

    The first time, the model is downloaded (about 1.2 GB).

    Args:
        model_name: Name of the model on Hugging Face.

    Returns:
        The tokenizer and the model.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model: Any = AutoModelForCausalLM.from_pretrained(model_name)
    return tokenizer, model.to(pick_device())


def generate(prompt: str, tokenizer: Any, model: Any,
             max_new_tokens: int = 256) -> str:
    """Ask the model a prompt and return its reply.

    Args:
        prompt: The message for the model.
        tokenizer: The tokenizer from load_model.
        model: The model from load_model.
        max_new_tokens: Maximum length of the reply, in tokens.

    Returns:
        The reply of the model.
    """
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                do_sample=False)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


def read_source(source: MinimalSource) -> str:
    """Return the text of a source, read from its file.

    Args:
        source: The file path and character range to read.

    Returns:
        The characters from first_character_index to last_character_index.
    """
    with open(source.file_path, encoding="utf-8") as file:
        text = file.read()
    return text[source.first_character_index:source.last_character_index]


def build_prompt(question: str, sources: List[MinimalSource]) -> str:
    """Build the message for the model: the context, then the question.

    Sources are added in order until MAX_CONTEXT_CHARACTERS is reached, so
    the prompt stays within the token budget of the model.

    Args:
        question: The question to answer.
        sources: The retrieved sources, best first.

    Returns:
        The prompt.
    """
    context = ""
    for number, source in enumerate(sources, start=1):
        part = (f"[Source {number}: {source.file_path}]\n"
                f"{read_source(source)}\n\n")
        if len(context) + len(part) > MAX_CONTEXT_CHARACTERS:
            break
        context += part
    return f"Context:\n{context}Question: {question}\nAnswer:"
