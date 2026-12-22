"""
llm.py

"""

import os

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

# Change the model without editing the code:
#   PowerShell:  $env:RAG_LLM_MODEL = "qwen2.5:7b"
MODEL_NAME = os.environ.get("RAG_LLM_MODEL", "qwen2.5:3b")


def generate_answer(prompt, temperature=0.1, stop=None):
    """
    Send a prompt to the LLM and return the generated text.

    stop: optional list of strings; generation is cut as soon as one appears
          (prevents the model from inventing a new "QUESTION :" after its answer).
    """

    options = {"temperature": temperature, "num_ctx": 4096}

    if stop:
        options["stop"] = stop

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=(30, 3600))
        response.raise_for_status()

    except requests.exceptions.ConnectionError as error:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_URL}. Is the server running, "
            f"and was the model downloaded (ollama pull {MODEL_NAME})?"
        ) from error

    return response.json()["response"].strip()


if __name__ == "__main__":

    print(generate_answer("Qu'est-ce qu'une inscription administrative ?"))
