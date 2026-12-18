"""
LLM 與 Embedding 呼叫（OpenAI 相容 API）
預設接 Google Gemini；也可以改接 OpenAI 或本機 Ollama。
- 自動重試：遇到 429（超過免費額度速率）或 5xx 會等待後重試
- JSON 模式：模型輸出不是合法 JSON 或缺欄位時，帶著錯誤提示重問一次
- 呼叫紀錄：每次呼叫的提示詞、原始輸出、耗時都記在 last_calls，供「開發者模式」顯示
"""
import json
import re
import threading
import time

import requests

from . import config


class LLMError(Exception):
    pass


_local = threading.local()


def available() -> bool:
    return bool(config.API_KEY) or config.IS_LOCAL


def last_calls() -> list[dict]:
    return getattr(_local, "calls", [])


def reset_calls():
    _local.calls = []


def _record(entry: dict):
    calls = getattr(_local, "calls", [])
    calls.append(entry)
    _local.calls = calls[-10:]


def _post(path: str, body: dict, timeout: int = 90) -> dict:
    if not available():
        raise LLMError("尚未設定 API Key")
    headers = {"Authorization": f"Bearer {config.API_KEY or 'local'}"}
    last = ""
    for attempt in range(4):
        try:
            r = requests.post(f"{config.BASE_URL}{path}", headers=headers, json=body, timeout=timeout)
        except requests.RequestException as e:
            last = str(e)
            time.sleep(2 * (attempt + 1))
            continue
        if r.ok:
            return r.json()
        last = f"HTTP {r.status_code}: {r.text[:300]}"
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))  # 免費額度有每分鐘上限，退避後重試
            continue
        break
    raise LLMError(last)


def chat(system: str, user: str, temperature: float = 0.7, tag: str = "") -> str:
    body = {
        "model": config.MODEL,
        "temperature": temperature,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }
    if config.REASONING:
        body["reasoning_effort"] = config.REASONING
    t0 = time.time()
    data = _post("/chat/completions", body)
    text = (data["choices"][0]["message"].get("content") or "").strip()
    _record({"tag": tag, "system": system, "user": user, "output": text,
             "seconds": round(time.time() - t0, 1)})
    return text


def parse_json(raw: str) -> dict:
    raw = re.sub(r"```(?:json)?", "", raw)
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("找不到 JSON")
    return json.loads(m.group(0))


JSON_RULE = "\n\n【輸出格式】只輸出一個 JSON 物件，不要加 ``` 或任何說明文字。"


def chat_json(system: str, user: str, required: tuple = (), tag: str = "") -> dict:
    prompt = user
    for _ in range(2):
        raw = chat(system + JSON_RULE, prompt, temperature=0.3, tag=tag)
        try:
            obj = parse_json(raw)
            missing = [k for k in required if k not in obj]
            if not missing:
                return obj
            problem = f"缺少欄位：{', '.join(missing)}"
        except (ValueError, json.JSONDecodeError) as e:
            problem = f"不是合法 JSON（{e}）"
        prompt = f"{user}\n\n（上一次的輸出{problem}。請重新輸出，只輸出 JSON。）"
    raise LLMError(f"模型連續兩次沒有輸出正確 JSON：{problem}")


def embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 50):
        data = _post("/embeddings", {"model": config.EMBED_MODEL, "input": texts[i:i + 50]})
        rows = sorted(data["data"], key=lambda d: d.get("index", 0))
        vectors.extend(r["embedding"] for r in rows)
    return vectors
