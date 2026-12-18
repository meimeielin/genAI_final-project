# MindBridge 心橋 — 精神疾病語言共感 Agent

> Bridge the words, reach the mind.　在被扭曲的語言之間，搭一座理解的橋。

生成式 AI 課程期末專案。使用 **Google Gemini** 搭配 **RAG** 與**多 Agent 協作**，讓一般人理解精神疾病症狀可能如何影響語言的「接收」與「表達」，並透過對話演練學會支持性的溝通。

![系統架構圖](docs/images/architecture.png)

## 功能
| 功能 | 說明 |
|---|---|
| 🏠 自由提問 | Router Agent 判斷意圖，自動交給對應的 Agent |
| 📖 知識問答 | RAG 檢索衛教資料，只根據資料回答並附出處 |
| 👂 視角轉換 | 一句話在對方耳中可能的樣子 + 認知機制 + 更好的說法 |
| 💬 反向翻譯 | 對方話語背後可能的感受與需要 + 建議回應 |
| 🎭 對話演練 | Persona Agent 扮演「小安」，Coach Agent 每回合評分；信任度隨回應改變，結束後產生報告 |
| 🛡 SafetyGuard | 輸入端偵測危機（關鍵字＋LLM），輸出端遮蔽貶義詞與自傷細節 |
| 🛠 開發者模式 | 顯示檢索分數、提示詞與模型原始輸出 |

## 使用的模型
- 生成：Gemini（預設 `gemini-3.8-flash`，透過 OpenAI 相容 API）
- 向量：Gemini Embedding（`gemini-embedding-001`）
- 可改接 OpenAI 或本機 Ollama（設定 `LLM_BASE_URL`、`LLM_MODEL`）

## 本機執行
```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # 填入 GEMINI_API_KEY
streamlit run app.py
```

## 部署到 Streamlit Community Cloud（免費、有公開網址）
1. 到 <https://share.streamlit.io> 用 GitHub 登入 → **Create app** → **Deploy a public app from GitHub**
2. Repository 選 `meimeielin/genAI_final-project`，Branch `main`，Main file `app.py`
3. **Advanced settings → Secrets** 貼上：`GEMINI_API_KEY = "你的 Key"`
4. App URL 可自訂（例如 `mindbridge-genai`）→ **Deploy**

## 自動測試
```bash
export GEMINI_API_KEY=你的Key
python -m eval.run_eval            # 約 60 次模型呼叫，產生 eval/report.md
python -m eval.run_eval --offline  # 只跑不需要模型的部分
```
測試內容：危機偵測（14 組）、意圖分派（10 組）、RAG 檢索（10 組，比較三種檢索方式）、視角轉換提示詞 v1 vs 最終版（8 組）、反向翻譯（4 組）、Coach 評分與人工標註一致性（9 組）、特殊輸入穩定性（5 組）。

## 專案結構
```
app.py                 Streamlit 網頁
mindbridge/
  agents.py            SafetyGuard、Router、Knowledge、Perspective、Reverse、Persona、Coach
  prompts.py           所有提示詞（保留 v1 與最終版）
  rag.py               知識庫切塊與混合檢索
  llm.py               Gemini 呼叫、JSON 驗證、自動重試
  config.py            讀取 API Key 與模型設定
  knowledge/           知識庫（Markdown）
eval/run_eval.py       自動測試
tests/fake_llm.py      假模型伺服器（驗證程式流程用）
docs/                  專案發想與概念圖
```

> ⚠️ 本專案為心理衛生教育用途，不提供診斷或治療。如果你正感到痛苦，請撥打 1925 安心專線（24 小時）。
