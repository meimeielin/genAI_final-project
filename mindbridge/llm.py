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
    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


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


def _post(path: str, body: dict, timeout: int | None = None) -> dict:
    """呼叫 API。最多試 2 次，每次最多等 config.TIMEOUT 秒，避免畫面一直卡在「處理中」。"""
    timeout = timeout or config.TIMEOUT
    if not available():
        raise LLMError("尚未設定 API Key（請到 Streamlit 的 Settings → Secrets 設定 GEMINI_API_KEY，再 Reboot app）")
    headers = {"Authorization": f"Bearer {config.API_KEY or 'local'}"}
    last = ""
    status = 0
    for attempt in range(2):
        try:
            r = requests.post(f"{config.BASE_URL}{path}", headers=headers, json=body, timeout=timeout)
        except requests.Timeout:
            last, status = f"等候 {timeout} 秒仍沒有回應（模型 {body.get('model')}）", 504
            break
        except requests.RequestException as e:
            last = f"連線失敗：{e}"
            time.sleep(2)
            continue
        if r.ok:
            return r.json()
        status = r.status_code
        last = f"HTTP {r.status_code}（{body.get('model')}）：{r.text[:250]}"
        if r.status_code == 429 and attempt == 0:  # 超過每分鐘額度：稍等再試一次
            time.sleep(min(int(float(r.headers.get("Retry-After", 6) or 6)), 10))
            continue
        break  # 503 塞車、404 等直接回報，交給上層換備用模型
    _local.last_error = last
    raise LLMError(last, status)


def last_error() -> str:
    return getattr(_local, "last_error", "")


def ping() -> str:
    """側邊欄「測試模型連線」用：回傳模型的一句回覆，失敗時丟出 LLMError。"""
    reply = chat("只回覆兩個字：正常", "測試", temperature=0, tag="連線測試")
    return f"{reply}（{used_model()}）"


RETRYABLE = (404, 429, 500, 502, 503, 504)
_DEAD: set[str] = set()          # 回 404（已下架）的模型，本次執行不再嘗試
_AUTO: list[str] | None = None   # 自動查到的備用模型（快取）


def _version(name: str) -> float:
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


def fallback_models() -> list[str]:
    """向 API 查詢目前可用的 Flash 模型，新版優先、正式版優先於 preview，最多 3 個。"""
    global _AUTO
    if not config.AUTO_FALLBACK:
        return config.FALLBACK_MODELS
    if _AUTO is None:
        try:
            r = requests.get(f"{config.BASE_URL}/models", timeout=10,
                             headers={"Authorization": f"Bearer {config.API_KEY}"})
            r.raise_for_status()
            names = [d.get("id", "").split("/")[-1] for d in r.json().get("data", [])]
            skip = ("embedding", "image", "tts", "audio", "live", "vision", "thinking-exp")
            flash = [n for n in names if "flash" in n and not any(k in n for k in skip)
                     and n != config.MODEL]
            flash.sort(key=lambda n: (-_version(n), "lite" in n, "preview" in n or "exp" in n, n))
            _AUTO = flash[:3]
        except Exception:
            _AUTO = []
    return _AUTO


def chat(system: str, user: str, temperature: float = 0.7, tag: str = "") -> str:
    """依序嘗試主模型與備用模型，第一個成功的就回傳。"""
    errors = []
    for model in [config.MODEL] + fallback_models():
        if model in _DEAD:
            continue
        body = {"model": model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if not config.omit_temperature(model):  # Gemini 3 建議維持預設溫度 1.0
            body["temperature"] = temperature
        if config.REASONING:
            body["reasoning_effort"] = config.REASONING
        t0 = time.time()
        try:
            data = _post("/chat/completions", body)
        except LLMError as e:
            errors.append(str(e))
            if e.status == 404:
                _DEAD.add(model)
            if e.status in RETRYABLE:
                continue
            raise
        text = (data["choices"][0]["message"].get("content") or "").strip()
        _record({"tag": tag, "model": model, "system": system, "user": user, "output": text,
                 "seconds": round(time.time() - t0, 1)})
        _local.model = model
        return text
    raise LLMError("所有模型都暫時無法回應：" + " ／ ".join(e[:120] for e in errors), 503)


def used_model() -> str:
    return getattr(_local, "model", config.MODEL)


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
