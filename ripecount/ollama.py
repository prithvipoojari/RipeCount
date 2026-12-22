"""Minimal local Ollama transport shared by the text and vision experiments."""

from http.client import HTTPConnection, HTTPException
import json


def _read_stream(response, stop):
    text = ""
    for line in response:
        chunk = json.loads(line)
        message = chunk.get("message") if isinstance(chunk, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Invalid stream from local Ollama")
        text += message["content"]
        if chunk.get("done") is True:
            return {**chunk, "message": {"content": text}}
        if stop(text):
            return {"done": True, "done_reason": "repetition", "message": {"content": text}}
    raise ValueError("Incomplete response from local Ollama")


def chat(payload, *, stop=None):
    """Return a single chat response, leaving token-limit handling to each caller."""
    model = payload.get("model")
    if model not in ("qwen3:4b", "qwen3-vl:4b-instruct"):
        raise ValueError("Expected a local qwen3:4b or qwen3-vl:4b-instruct model")

    # A direct connection ignores HTTP proxy settings and never follows redirects.
    connection = HTTPConnection("127.0.0.1", 11434, timeout=300)
    try:
        connection.request("POST", "/api/chat", json.dumps({**payload, "stream": stop is not None}),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status == 404:
            raise ValueError(f"Model unavailable. Run 'ollama pull {model}' and retry.")
        if response.status != 200:
            raise ValueError(f"Local Ollama returned HTTP {response.status} for {model}")
        with response:
            result = json.load(response) if stop is None else _read_stream(response, stop)
    except (OSError, HTTPException) as exc:
        raise ValueError("Could not reach Ollama at 127.0.0.1:11434. Start Ollama and retry.") from exc
    finally:
        connection.close()
    if not (isinstance(result, dict) and result.get("done") is True
            and isinstance(result.get("message"), dict)
            and isinstance(result["message"].get("content"), str)):
        raise ValueError("Incomplete response from local Ollama")
    return result
