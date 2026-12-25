"""Local model transport and per-invocation measurements."""

import json
from threading import Lock
from time import perf_counter
from urllib.request import Request, urlopen

from examples.performance.on_call import MODEL

URL = "http://127.0.0.1:11434/api/"
OPTIONS = {"temperature": 0, "seed": 7, "num_predict": 32}


def request(path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def parse_output(raw, choices):
    if not choices:
        return raw.strip().casefold()
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        return "invalid"
    return result if result in choices else "invalid"


class Ollama:
    def __init__(self, model=MODEL, max_calls=750):
        self.model = model
        self.options = dict(OPTIONS)
        self.max_calls = max_calls
        self.count = 0
        self.lock = Lock()
        self.digest = self.local_digest()
        self.version = request("version")["version"]

    def verify(self):
        if self.digest != self.local_digest() or self.version != request("version")["version"]:
            raise RuntimeError("Ollama or the model changed during the comparison")

    def local_digest(self):
        for model in request("tags")["models"]:
            if model["name"] != self.model:
                continue
            if (
                model.get("remote_model")
                or model.get("remote_host")
                or "cloud" in self.model.casefold()
            ):
                break
            return model["digest"]
        raise ValueError(f"Choose a locally installed Ollama model, got {self.model!r}")

    def __call__(self, system, user, choices=()):
        with self.lock:
            if self.count >= self.max_calls:
                raise RuntimeError(f"Stopped at the limit of {self.max_calls} model calls")
            self.count += 1
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "options": self.options,
        }
        if choices:
            body["format"] = {"type": "string", "enum": list(choices)}
        start = perf_counter()
        result = request("chat", body)
        if result.get("error") or not result.get("done") or result.get("model") != self.model:
            raise RuntimeError(result.get("error", "Incomplete or mismatched model response"))
        raw = result["message"]["content"]
        return {
            "output": parse_output(raw, choices),
            "raw_output": raw,
            "format": body.get("format"),
            "input_tokens": result["prompt_eval_count"],
            "output_tokens": result["eval_count"],
            "latency_ms": round(1000 * (perf_counter() - start), 3),
            "stop": result.get("done_reason"),
        }
