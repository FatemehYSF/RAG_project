"""Generate answers with the Qwen language model."""

from typing import Any, Tuple

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-0.6B"


def load_model(model_name: str = MODEL_NAME) -> Tuple[Any, Any]:
    """Load the tokenizer and the model.

    The first time, the model is downloaded (about 1.2 GB).

    Args:
        model_name: Name of the model on Hugging Face.

    Returns:
        The tokenizer and the model.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return tokenizer, model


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
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()
