"""Thin, defensive wrapper around a LOCAL Ollama server (open-weights Llama 3)."""
import json
import os
import re
import time

import requests
from dotenv import load_dotenv

load_dotenv()


class LLMError(Exception):
    """Raised when the LLM is unreachable, times out or returns unusable output."""


def parse_json_loose(text):
    """Parse JSON even if the model wrapped it in prose or markdown fences."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    raise LLMError("Model did not return valid JSON.")


class OllamaClient:
    def __init__(self, host=None, model=None, timeout=None, retries=2):
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3")
        self.timeout = float(timeout or os.getenv("OLLAMA_TIMEOUT", 120))
        self.retries = retries
        self.api_key = os.getenv("OLLAMA_API_KEY", "")
        self.call_log = []  # transparency: every call, its latency and its raw output

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def is_available(self):
        """True if the server answers and the configured model has been pulled."""
        try:
            r = requests.get(f"{self.host}/api/tags", headers=self._headers(), timeout=3)
            names = [m["name"].split(":")[0] for m in r.json().get("models", [])]
            return self.model.split(":")[0] in names
        except Exception:
            return False

    def _chat(self, system, user, json_mode):
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.0, "seed": 42},  # deterministic -> reproducible demo
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if json_mode:
            payload["format"] = "json"
        last_error = None
        for attempt in range(self.retries + 1):
            try:
                start = time.time()
                r = requests.post(f"{self.host}/api/chat", json=payload,
                                  headers=self._headers(), timeout=self.timeout)
                r.raise_for_status()
                content = r.json()["message"]["content"]
                self.call_log.append({"model": self.model, "seconds": round(time.time() - start, 2),
                                      "json_mode": json_mode, "user_prompt": user[:200],
                                      "raw_output": content[:400]})
                return content
            except (requests.RequestException, KeyError, ValueError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(1.0 * (attempt + 1))
        raise LLMError(f"Ollama call failed after {self.retries + 1} attempt(s): {last_error}")

    def chat_json(self, system, user):
        return parse_json_loose(self._chat(system, user, json_mode=True))

    def chat_text(self, system, user):
        return self._chat(system, user, json_mode=False).strip()
