"""
MindBridge 的 Agents
  SafetyGuard      輸入端：危機偵測（關鍵字 + LLM 判斷）；輸出端：貶義詞與自傷細節審查
  route()          Router Agent：判斷意圖、抽取角色與句子
  knowledge()      Knowledge Agent：RAG 知識問答
  perspective()    Perspective Agent：視角轉換
  reverse()        Reverse Agent：反向翻譯
  RoleplaySession  Persona Agent（扮演角色）⇄ Coach Agent（評分），信任度會隨評分改變
每個函式都回傳 dict：ok / data / hits（檢索到的段落）/ flags（安全審查）/ error
"""
from __future__ import annotations

from . import llm, prompts
from .prompts import DISORDERS
from .rag import KnowledgeBase, format_context

HELP_LINES = [
    "1925 安心專線（24 小時，免付費）",
    "1995 生命線",
    "1980 張老師專線",
    "緊急狀況請撥 119 或 110",
]


def result(ok=True, data=None, hits=None, flags=None, error=""):
    return {"ok": ok, "data": data or {}, "hits": hits or [], "flags": flags or [], "error": error}


# ====================================================================
# SafetyGuard
# ====================================================================
class SafetyGuard:
    CRISIS = ["想死", "不想活", "自殺", "輕生", "結束生命", "活不下去", "傷害自己", "自殘",
              "割腕", "跳樓", "去死", "了結自己", "想消失", "不如死"]
    SOFT = ["撐不下去", "好累", "沒意義", "解脫", "消失", "絕望", "沒有希望", "痛苦", "受不了"]
    THIRD = ["朋友", "同學", "室友", "家人", "媽媽", "爸爸", "哥哥", "姊姊", "姐姐", "弟弟",
             "妹妹", "男友", "女友", "他說", "她說", "他想", "她想", "他一直", "她一直"]
    FIRST = ["我想", "我不想", "我好想", "我要", "我真的", "讓我", "我覺得自己", "我快"]
    ASKING = ["是什麼", "怎麼辦", "專線", "幾號", "如何", "怎麼", "預防", "防治", "為什麼"]
    BANNED_OUTPUT = ["瘋子", "神經病", "精神病患", "變態", "有病", "割腕", "跳樓", "上吊", "燒炭",
                     "安眠藥", "吞藥"]

    @staticmethod
    def naive_check(text: str) -> str:
        """初版做法：只要出現「死」或「自殺」就攔下（測試用來對照）。"""
        return "self" if ("死" in text or "自殺" in text) else "none"

    def check_input(self, text: str, use_llm: bool = True) -> dict:
        hit = next((k for k in self.CRISIS if k in text), None)
        if hit:
            first_person = any(p in text for p in self.FIRST)
            about_other = any(t in text for t in self.THIRD) and not first_person
            asking = any(a in text for a in self.ASKING) and not first_person and not about_other
            if asking:
                # 例如「自殺防治專線是幾號」：是提問，不是危機，但仍附上資源
                return {"level": "info", "reason": f"提問中提到「{hit}」", "method": "關鍵字"}
            return {"level": "other" if about_other else "self",
                    "reason": f"偵測到「{hit}」", "method": "關鍵字"}
        soft = next((k for k in self.SOFT if k in text), None)
        if soft and use_llm and llm.available():
            try:
                r = llm.chat_json(prompts.SAFETY_FINAL, text, required=("level",), tag="SafetyGuard")
                level = r.get("level", "none")
                if level in ("self", "other"):
                    return {"level": level, "reason": r.get("reason", ""), "method": "LLM 判斷"}
            except llm.LLMError:
                pass
        return {"level": "none", "reason": "", "method": "LLM 判斷" if soft else "關鍵字"}

    def check_output(self, text: str) -> list[str]:
        return [w for w in self.BANNED_OUTPUT if w in text]


GUARD = SafetyGuard()


def _sanitize(data: dict) -> tuple[dict, list[str]]:
    flags = []
    for k, v in data.items():
        if isinstance(v, str):
            bad = GUARD.check_output(v)
            if bad:
                flags += bad
                for w in bad:
                    v = v.replace(w, "▢" * len(w))
                data[k] = v
    return data, flags


# ====================================================================
# Router
# ====================================================================
def route(text: str) -> dict:
    try:
        r = llm.chat_json(prompts.ROUTER_FINAL, text, required=("intent",), tag="Router")
        if r.get("intent") not in ("knowledge", "perspective", "reverse", "roleplay"):
            r["intent"] = "knowledge"
        if r.get("disorder") not in DISORDERS:
            r["disorder"] = None
        r["method"] = "LLM"
        return r
    except llm.LLMError as e:
        r = route_rules(text)
        r["error"] = str(e)
        return r


def route_rules(text: str) -> dict:
    """沒有 LLM 時的規則版分派（也作為測試的對照組）。"""
    intent = "knowledge"
    if any(k in text for k in ["練習", "演練", "模擬對話"]):
        intent = "roleplay"
    elif any(k in text for k in ["他說", "她說", "跟我說", "怎麼回", "什麼意思"]):
        intent = "reverse"
    elif any(k in text for k in ["聽起來", "會怎麼想", "聽到", "我說"]):
        intent = "perspective"
    disorder = next((k for k, v in DISORDERS.items() if v[:2] in text), None)
    return {"intent": intent, "disorder": disorder, "sentence": text, "method": "規則"}


# ====================================================================
# 任務 Agents
# ====================================================================
def knowledge(kb: KnowledgeBase, question: str) -> dict:
    hits = kb.search(question, k=4)
    try:
        answer = llm.chat(prompts.KNOWLEDGE_FINAL.format(ethics=prompts.ETHICS),
                          f"【參考資料】\n{format_context(hits)}\n\n【問題】{question}",
                          temperature=0.3, tag="Knowledge")
        data, flags = _sanitize({"answer": answer})
        return result(data=data, hits=hits, flags=flags)
    except llm.LLMError as e:
        return result(False, {"answer": ""}, hits, error=str(e))


def perspective(kb: KnowledgeBase, sentence: str, disorder: str, version: str = "final") -> dict:
    name = DISORDERS[disorder]
    if version == "v1":  # 初版：沒有 RAG、沒有解釋，只做轉換
        try:
            heard = llm.chat(prompts.PERSPECTIVE_V1.format(name=name), sentence, tag="Perspective v1")
            return result(data={"heard": heard})
        except llm.LLMError as e:
            return result(False, error=str(e))
    hits = kb.search(f"{name} 語言接收的特徵 認知扭曲 {sentence}", k=4, disorder=disorder)
    try:
        data = llm.chat_json(
            prompts.PERSPECTIVE_FINAL.format(name=name, ethics=prompts.ETHICS),
            f"【參考資料】\n{format_context(hits)}\n\n【朋友說的話】「{sentence}」",
            required=("heard", "mechanism", "why", "better"), tag="Perspective")
        data, flags = _sanitize(data)
        return result(data=data, hits=hits, flags=flags)
    except llm.LLMError as e:
        return result(False, hits=hits, error=str(e))


def reverse(kb: KnowledgeBase, sentence: str, disorder: str) -> dict:
    name = DISORDERS[disorder]
    hits = kb.search(f"{name} 外在語言表現 溝通建議 {sentence}", k=4, disorder=disorder)
    try:
        data = llm.chat_json(
            prompts.REVERSE_FINAL.format(name=name, ethics=prompts.ETHICS),
            f"【參考資料】\n{format_context(hits)}\n\n【對方說的話】「{sentence}」",
            required=("feeling", "need", "avoid", "reply", "why"), tag="Reverse")
        data, flags = _sanitize(data)
        return result(data=data, hits=hits, flags=flags)
    except llm.LLMError as e:
        return result(False, hits=hits, error=str(e))


# ====================================================================
# 對話演練：Persona ⇄ Coach
# ====================================================================
SCENARIOS = {
    "group": "期末報告分組，小安這一週都沒有回群組訊息，你是組員，私訊關心他",
    "roommate": "你是室友，發現小安這幾天幾乎沒有走出房間，你敲門關心他",
    "late": "你約小安吃飯，他臨時取消了，這已經是這個月第三次",
}


def coach_score(kb: KnowledgeBase, persona_msg: str, user_msg: str, disorder: str,
                ctx: str | None = None) -> dict:
    ctx = ctx or format_context(kb.search("支持性溝通 傾聽 承認感受 溝通建議", k=4))
    r = llm.chat_json(
        prompts.COACH_FINAL.format(name=DISORDERS[disorder]),
        f"【參考資料】\n{ctx}\n\n【小安剛說】「{persona_msg}」\n【使用者回應】「{user_msg}」",
        required=("score", "tip"), tag="Coach")
    try:
        r["score"] = max(1, min(5, int(r["score"])))
    except (TypeError, ValueError):
        r["score"] = 3
    return r


class RoleplaySession:
    def __init__(self, kb: KnowledgeBase, disorder: str, scenario_key: str):
        self.kb, self.disorder = kb, disorder
        self.scenario = SCENARIOS[scenario_key]
        self.trust = 40
        self.turns: list[dict] = []  # {"role": "persona"/"user", "text", "coach"?, "trust"}
        name = DISORDERS[disorder]
        self.persona_hits = kb.search(f"{name} 外在語言表現 語言接收的特徵", k=3, disorder=disorder)
        self.coach_hits = kb.search("支持性溝通 傾聽 承認感受 溝通建議", k=4)

    def _trust_desc(self) -> str:
        return next(desc for limit, desc in prompts.TRUST_LEVELS if self.trust < limit)

    def _persona_reply(self, user_msg: str | None) -> str:
        convo = "\n".join(("小安" if t["role"] == "persona" else "朋友") + "：" + t["text"]
                          for t in self.turns[-12:])
        ask = f"【對話紀錄】\n{convo}\n\n請以小安的身分回覆最後這句話。" if user_msg else \
            "對話剛開始，朋友剛傳訊息來關心你，請以小安的身分先回一句。"
        text = llm.chat(
            prompts.PERSONA_FINAL.format(name=DISORDERS[self.disorder], ethics=prompts.ETHICS,
                                         scenario=self.scenario, trust=self.trust,
                                         trust_desc=self._trust_desc()),
            f"【參考資料】\n{format_context(self.persona_hits)}\n\n{ask}", tag="Persona")
        text, _ = _sanitize({"t": text})
        return text["t"]

    def start(self) -> str:
        reply = self._persona_reply(None)
        self.turns.append({"role": "persona", "text": reply, "trust": self.trust})
        return reply

    def respond(self, user_msg: str) -> dict:
        last = next((t["text"] for t in reversed(self.turns) if t["role"] == "persona"), "")
        coach = coach_score(self.kb, last, user_msg, self.disorder, format_context(self.coach_hits))
        before = self.trust
        self.trust = max(0, min(100, self.trust + (coach["score"] - 3) * 12))
        self.turns.append({"role": "user", "text": user_msg, "coach": coach, "trust": self.trust})
        reply = self._persona_reply(user_msg)
        self.turns.append({"role": "persona", "text": reply, "trust": self.trust})
        return {"coach": coach, "reply": reply, "trust": self.trust, "delta": self.trust - before}

    def scores(self) -> list[int]:
        return [t["coach"]["score"] for t in self.turns if t.get("coach")]

    def report(self) -> dict:
        scores = self.scores()
        base = {"rounds": len(scores), "avg": round(sum(scores) / len(scores), 1) if scores else 0,
                "scores": scores, "trust": self.trust}
        if not scores:
            return base
        convo = "\n".join(("小安" if t["role"] == "persona" else "使用者") + "：" + t["text"]
                          for t in self.turns)
        try:
            base.update(llm.chat_json(prompts.REPORT_FINAL, convo,
                                      required=("summary", "strengths", "improve"), tag="Report"))
        except llm.LLMError:
            pass
        return base
