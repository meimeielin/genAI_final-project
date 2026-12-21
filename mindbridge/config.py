"""設定：優先讀環境變數，其次讀 Streamlit Secrets（部署到 Streamlit Cloud 時使用）。"""
import os

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


def _get(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return str(st.secrets.get(name, default))
    except Exception:
        return default


API_KEY = _get("LLM_API_KEY") or _get("GEMINI_API_KEY")
BASE_URL = _get("LLM_BASE_URL", GEMINI_BASE).rstrip("/")
MODEL = _get("LLM_MODEL", "gemini-3.8-flash")
EMBED_MODEL = _get("EMBED_MODEL", "gemini-embedding-001")
# Gemini 的思考模型可用 reasoning_effort 調整速度；其他服務預設不送這個參數
REASONING = _get("LLM_REASONING", "low" if "generativelanguage" in BASE_URL else "")
IS_LOCAL = "localhost" in BASE_URL or "127.0.0.1" in BASE_URL
# Gemini 3 系列官方建議維持預設溫度 1.0，調低可能造成重複輸出或變慢，所以不送 temperature
# 主模型塞車（503）或超過額度（429）時，依序改用備用模型
# 備用模型：預設啟動時向 API 查詢目前可用的 Flash 模型（見 llm.fallback_models）。
# 也可以在 Secrets 用 LLM_FALLBACK_MODELS 指定，以逗號分隔。
FALLBACK_MODELS = [m.strip() for m in _get("LLM_FALLBACK_MODELS").split(",") if m.strip() and m.strip() != MODEL]
AUTO_FALLBACK = not FALLBACK_MODELS and "generativelanguage" in BASE_URL


def omit_temperature(model: str) -> bool:
    return "gemini-3" in model
TIMEOUT = int(_get("LLM_TIMEOUT", "45"))
