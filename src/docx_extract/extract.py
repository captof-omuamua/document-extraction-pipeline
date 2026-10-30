"""Extract a document into JSON with a confidence for every field.

Methods (same model, same schema, so the comparison isolates the input):
  vlm         the page images go to the vision-language model
  ocr         RapidOCR reads the page; the model gets only the text
  ocr_oracle  the dataset's own OCR words (CORD only): OCR errors removed, for diagnosis

Confidence of a field = the model's probability for that value: exp(sum of the log-probs of
the value's tokens), found by scanning the generated JSON for each leaf's character span.
"""

import base64
import io
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from PIL import Image


@dataclass
class Extraction:
    data: dict | None  # None if the reply was not valid JSON
    confidence: dict[str, float] = field(default_factory=dict)  # "menu.0.nm" -> 0..1
    truncated: bool = False
    seconds: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


def image_url(path: str | Path, max_side: int) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# --- which characters of the JSON text belong to which field ----------------------------------


def leaf_spans(text: str) -> list[tuple[str, int, int]]:
    """(path, start, end) for every leaf value in a JSON text; strings without their quotes.
    Paths look like "menu.0.nm". Assumes valid JSON (it comes from schema-constrained output)."""
    spans, i = [], 0

    def skip():
        nonlocal i
        while i < len(text) and text[i] in " \t\r\n":
            i += 1

    def string_end(j: int) -> int:  # j = index after the opening quote
        while text[j] != '"':
            j += 2 if text[j] == "\\" else 1
        return j

    def value(path: str):
        nonlocal i
        skip()
        c = text[i]
        if c == "{":
            i += 1
            skip()
            if text[i] == "}":
                i += 1
                return
            while True:
                skip()
                end = string_end(i + 1)
                key = json.loads(text[i : end + 1])
                i = end + 1
                skip()
                i += 1  # the colon
                value(f"{path}.{key}" if path else key)
                skip()
                if text[i] == ",":
                    i += 1
                    continue
                i += 1  # closing brace
                return
        if c == "[":
            i += 1
            skip()
            if text[i] == "]":
                i += 1
                return
            k = 0
            while True:
                value(f"{path}.{k}")
                k += 1
                skip()
                if text[i] == ",":
                    i += 1
                    continue
                i += 1  # closing bracket
                return
        if c == '"':
            end = string_end(i + 1)
            spans.append((path, i + 1, end))
            i = end + 1
            return
        start = i
        while i < len(text) and text[i] not in ",}] \t\r\n":
            i += 1
        spans.append((path, start, i))

    value("")
    return spans


def field_confidence(text: str, tokens: list[tuple[str, float]]) -> dict[str, float]:
    """Map token log-probs onto each leaf's characters."""
    starts, pos = [], 0
    for tok, _ in tokens:
        starts.append(pos)
        pos += len(tok)
    out = {}
    for path, a, b in leaf_spans(text):
        lp = [lp for (tok, lp), s in zip(tokens, starts, strict=True) if s < b and s + len(tok) > a]
        out[path] = round(math.exp(sum(lp)), 4) if lp else 1.0
    return out


# --- requests ----------------------------------------------------------------------------------


def clean(x):
    """Drop empty strings, lists and objects: the model sometimes writes "" for absent fields."""
    if isinstance(x, dict):
        out = {k: clean(v) for k, v in x.items()}
        return {k: v for k, v in out.items() if v not in ("", [], {}, None)}
    if isinstance(x, list):
        return [v for v in (clean(v) for v in x) if v not in ("", [], {}, None)]
    return x.strip() if isinstance(x, str) else x


def body(model: str, prompt: str, schema: dict, images: list[str], max_tokens: int) -> dict:
    content = [{"type": "image_url", "image_url": {"url": u}} for u in images]
    content.append({"type": "text", "text": prompt})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "document", "schema": schema},
        },
        "logprobs": True,
    }


def parse(reply: dict, seconds: float) -> Extraction:
    choice = reply["choices"][0]
    text = choice["message"]["content"] or ""
    usage = reply.get("usage") or {}
    truncated = choice.get("finish_reason") == "length"
    try:
        data = json.loads(text)
    except ValueError:
        return Extraction(
            None,
            truncated=truncated,
            seconds=seconds,
            tokens_in=usage.get("prompt_tokens", 0),
            tokens_out=usage.get("completion_tokens", 0),
        )
    content = (choice.get("logprobs") or {}).get("content") or []
    tokens = [(c.get("token", ""), float(c.get("logprob", 0.0))) for c in content]
    # The token stream can carry a few extra characters after the JSON (end-of-reply tokens).
    conf = field_confidence(text, tokens) if "".join(t for t, _ in tokens).startswith(text) else {}
    data = clean(data)
    return Extraction(
        data,
        conf,
        truncated,
        seconds,
        usage.get("prompt_tokens", 0),
        usage.get("completion_tokens", 0),
    )


async def extract(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    schema: dict,
    images: list[str] | None = None,
    text: str | None = None,
    max_tokens: int = 4096,
) -> Extraction:
    """One document. `images` are data URLs (vlm); `text` is OCR output (ocr methods)."""
    if text is not None:
        prompt = f"{prompt}\n\nDocument text (from OCR):\n{text}"
    t = time.perf_counter()
    r = await client.post(
        f"{base_url}/v1/chat/completions",
        json=body(model, prompt, schema, images or [], max_tokens),
        timeout=300,
    )
    r.raise_for_status()
    return parse(r.json(), time.perf_counter() - t)


def ocr_text(path: str | Path, engine=None) -> str:
    """RapidOCR (CPU, pip-only), words regrouped into visual rows, read left to right."""
    from rapidocr_onnxruntime import RapidOCR

    engine = engine or RapidOCR()
    result, _ = engine(str(path))
    words = []
    for box, txt, _score in result or []:
        ys = [p[1] for p in box]
        words.append(((min(ys) + max(ys)) / 2, max(ys) - min(ys), min(p[0] for p in box), txt))
    rows: list[list] = []
    for w in sorted(words):
        if rows and abs(w[0] - rows[-1][0][0]) < 0.5 * max(w[1], rows[-1][0][1], 1):
            rows[-1].append(w)
        else:
            rows.append([w])
    return "\n".join(" ".join(t for *_, t in sorted(r, key=lambda w: w[2])) for r in rows)
