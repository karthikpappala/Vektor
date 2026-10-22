"""Groq API client — handles both narrative and chat requests."""
import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
HEADERS_BASE = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
}


MODELS_URL = "https://api.groq.com/openai/v1/models"

# Preferred order; anything else your key can use is tried after these.
PREFERRED_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-20b",
]
_NOT_CHAT = ("whisper", "tts", "guard", "orpheus", "embed", "playai", "distil")
_candidates_cache = {}
_active_model = {}


def _error_detail(resp) -> str:
    try:
        return resp.json()["error"]["message"]
    except Exception:
        return resp.text[:200]


def _candidates(api_key: str, headers: dict) -> list:
    """Models this key can use, best first."""
    if api_key in _candidates_cache:
        return _candidates_cache[api_key]
    try:
        r = requests.get(MODELS_URL, headers=headers, timeout=15)
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", [])]
        chat_ids = [i for i in ids if not any(t in i.lower() for t in _NOT_CHAT)]
        ordered = ([m for m in PREFERRED_MODELS if m in chat_ids]
                   + [i for i in chat_ids if i not in PREFERRED_MODELS])
    except Exception:
        ordered = []
    ordered = ordered or list(PREFERRED_MODELS)
    _candidates_cache[api_key] = ordered
    return ordered


def _is_reasoning(model: str) -> bool:
    return model.startswith("openai/gpt-oss") or "qwen3" in model or "deepseek-r1" in model


def _post(api_key: str, messages: list, temperature=0.35, max_tokens=500) -> str:
    """Try available models in order until one returns real text."""
    headers = {**HEADERS_BASE, "Authorization": f"Bearer {api_key}"}
    errors = []
    for model in _candidates(api_key, headers)[:4]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            # reasoning models "think" first, so they need a bigger budget
            "max_tokens": max_tokens * 4 if _is_reasoning(model) else max_tokens,
        }
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
        for _ in range(2):
            resp = requests.post(GROQ_URL, json=payload, headers=headers, timeout=45)
            if resp.status_code == 400 and "reasoning_effort" in payload:
                payload.pop("reasoning_effort")   # model rejected the option; retry plain
                continue
            break
        if resp.status_code == 401:
            raise RuntimeError("Invalid or expired Groq API key (401). Create a new key at console.groq.com/keys.")
        if resp.status_code != 200:
            errors.append(f"{model}: {resp.status_code} {_error_detail(resp)}")
            continue
        text = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        if text:
            _active_model[api_key] = model
            return text
        errors.append(f"{model}: empty reply")
    _candidates_cache.pop(api_key, None)
    raise RuntimeError("No Groq model produced a reply. " + " | ".join(errors))


def get_active_model(api_key: str) -> str:
    """Model that produced the last successful reply (for display)."""
    return _active_model.get(api_key, "Groq")


def generate_narrative(api_key: str, context_summary: str) -> str:
    system = (
        "You are a senior data analyst writing a short narrative briefing for a colleague. "
        "You have been given pre-computed findings about a dataset. Write 3-4 short paragraphs "
        "in plain English covering: what the data looks like, what stands out, risks or caveats, "
        "and what to do next. Reference actual numbers. Do NOT invent any facts. "
        "Do not use markdown headers or bullet points — write in flowing prose. "
        "Keep total length under 220 words. "
        "CRITICAL: when model results list both a cross-validated score and a single-split score, "
        "report ONLY the cross-validated score as the model's performance. "
        "If unsure, use the smaller, more conservative number."
    )
    return _post(api_key, [
        {"role": "system", "content": system},
        {"role": "user",   "content": f"Findings:\n\n{context_summary}\n\nWrite the briefing."},
    ], temperature=0.4, max_tokens=500)


def chat_turn(api_key: str, system_prompt: str, history: list) -> str:
    messages = [{"role": "system", "content": system_prompt}] + history
    return _post(api_key, messages, temperature=0.3, max_tokens=350)