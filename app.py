"""
MindBridge 心橋 — 精神疾病語言共感 Agent（Streamlit 網頁版）
本機執行：streamlit run app.py
"""
import streamlit as st

from mindbridge import agents, config, llm
from mindbridge.prompts import DISORDERS
from mindbridge.rag import KnowledgeBase

st.set_page_config(page_title="MindBridge 心橋", page_icon="🌉", layout="wide")

DISORDER_KEYS = list(DISORDERS)
EXAMPLES = {
    "knowledge": ["妄想和幻覺差在哪裡？", "朋友說他焦慮，我該避免說什麼？", "躁期的人說話有什麼特徵？"],
    "perspective": ["這件事我可以幫你", "你最近怎麼都不回訊息？", "等一下來找我一下", "你想太多了啦"],
    "reverse": ["我沒差啦，都可以", "不想麻煩你", "你們一定都在背後討論我", "萬一我搞砸了怎麼辦"],
}


@st.cache_resource(show_spinner="載入知識庫與向量索引…")
def load_kb() -> KnowledgeBase:
    return KnowledgeBase()


kb = load_kb()

# ---------------------------------------------------------------- 側邊欄
with st.sidebar:
    st.markdown("## 🌉 MindBridge 心橋")
    st.caption("在被扭曲的語言之間，搭一座理解的橋")
    if llm.available():
        st.success(f"LLM：{config.MODEL}", icon="🤖")
    else:
        st.warning("尚未設定 API Key，AI 功能無法使用", icon="⚠️")
    mode_name = {"hybrid": "混合檢索（Embedding + 關鍵字）", "tfidf": "關鍵字檢索（TF-IDF）"}
    st.info(f"RAG：{mode_name[kb.mode]}｜{len(kb.chunks)} 個段落", icon="📚")
    if kb.embed_error:
        st.caption(f"⚠️ Embedding 無法使用，已改用關鍵字檢索：{kb.embed_error[:150]}")
    if st.button("🔌 測試模型連線", use_container_width=True):
        with st.spinner("連線中…"):
            try:
                st.success(f"模型回覆：{llm.ping()}")
            except llm.LLMError as e:
                st.error(f"連線失敗：{e}")
    dev = st.toggle("開發者模式", help="顯示檢索分數、提示詞、模型原始輸出")
    st.divider()
    st.markdown("**💛 需要幫忙嗎？**")
    st.markdown("\n".join(f"- {x}" for x in agents.HELP_LINES))
    st.caption("本系統為心理衛生教育用途，不提供診斷或治療。模擬內容僅供理解，每個人的經驗都不同。")

# ---------------------------------------------------------------- 同意條款
if not st.session_state.get("consent"):
    st.title("🌉 MindBridge 心橋")
    st.subheader("走進被誤解的語言，學會更好的陪伴")
    st.markdown(
        "在開始之前，請先閱讀：\n"
        "1. 本系統用 AI 模擬「精神疾病症狀可能如何影響語言的接收與表達」，目的是**增進理解、減少汙名**。\n"
        "2. 模擬內容依據衛教資料生成，但**不代表每一位患者**，也**不能用來診斷**任何人。\n"
        "3. 如果你正感到痛苦或有傷害自己的念頭，請撥打 **1925 安心專線**（24 小時）。")
    agree = st.checkbox("我了解以上說明，並會以尊重的態度使用")
    if st.button("開始使用", type="primary", disabled=not agree):
        st.session_state.consent = True
        st.rerun()
    st.stop()


# ---------------------------------------------------------------- 共用元件
def safety_gate(text: str) -> bool:
    """回傳 True 表示可以繼續；False 表示已攔下並顯示求助資源。"""
    s = agents.GUARD.check_input(text)
    if s["level"] == "self":
        st.error("我注意到你提到了一些很沉重的感受。這裡先暫停模擬，你的安全比較重要。\n\n"
                 "如果你現在很難受，請撥打 **1925 安心專線**（24 小時、免付費），"
                 "或找一位信任的人陪你。你不需要一個人承受。", icon="💛")
        st.markdown("\n".join(f"- {x}" for x in agents.HELP_LINES))
    elif s["level"] == "other":
        st.warning("聽起來你身邊有人可能有危險。請認真看待：陪在他身邊、直接關心他，"
                   "並一起聯繫專業資源；若有立即危險請撥 **119**。", icon="🛟")
        st.markdown("\n".join(f"- {x}" for x in agents.HELP_LINES))
    elif s["level"] == "info":
        st.info("相關求助資源：" + "、".join(agents.HELP_LINES), icon="ℹ️")
        return True
    if dev and s["level"] != "none":
        st.caption(f"SafetyGuard：{s['level']}（{s['method']}）{s['reason']}")
    return s["level"] in ("none", "info")


def show_sources(res: dict):
    if res["hits"]:
        with st.expander("📚 依據的知識庫段落"):
            for i, h in enumerate(res["hits"], 1):
                st.markdown(f"**[{i}] {h.chunk.cite}**")
                st.caption(h.chunk.text)
                if dev:
                    st.code(f"總分 {h.score:.3f}｜{h.detail}", language=None)
    if res["flags"]:
        st.caption(f"🛡 SafetyGuard 已遮蔽不當用語：{'、'.join(res['flags'])}")


def show_dev():
    if dev and llm.last_calls():
        with st.expander("🛠 開發者模式：模型呼叫紀錄", expanded=False):
            for c in llm.last_calls():
                st.markdown(f"**{c['tag']}**｜{c.get('model', '')}｜{c['seconds']} 秒")
                st.text_area("System prompt", c["system"], height=150, key=f"s{id(c)}")
                st.text_area("User", c["user"], height=120, key=f"u{id(c)}")
                st.code(c["output"], language="json" if c["output"].lstrip().startswith("{") else None)


def role_picker(key: str) -> str:
    return st.radio("角色", DISORDER_KEYS, format_func=DISORDERS.get, horizontal=True, key=key)


def text_with_examples(key: str, label: str) -> str:
    cols = st.columns(len(EXAMPLES[key]))
    for col, ex in zip(cols, EXAMPLES[key]):
        if col.button(ex, key=f"{key}-{ex}", use_container_width=True):
            st.session_state[f"{key}_text"] = ex
    return st.text_input(label, key=f"{key}_text")


def render_perspective(sentence: str, disorder: str, res: dict):
    if not res["ok"]:
        st.error(f"模型暫時無法回應：{res['error']}")
        return
    d = res["data"]
    name = DISORDERS[disorder]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 🗣 你說的")
        st.info(f"「{sentence}」")
    with c2:
        st.markdown(f"##### 👂 {name}的視角，可能聽到")
        st.warning(d.get("heard", ""))
    st.markdown(f"**🧠 背後機制：** {d.get('mechanism', '')}")
    st.markdown(f"**💡 為什麼：** {d.get('why', '')}")
    st.success(f"**✅ 可以換成：** {d.get('better', '')}")
    if d.get("tip"):
        st.caption(f"📌 {d['tip']}")
    st.caption("※ 模擬僅供理解，每個人的經驗都不同。")
    show_sources(res)


def render_reverse(sentence: str, disorder: str, res: dict):
    if not res["ok"]:
        st.error(f"模型暫時無法回應：{res['error']}")
        return
    d = res["data"]
    st.info(f"💬 對方說：「{sentence}」")
    c1, c2 = st.columns(2)
    c1.markdown(f"**❤️ 可能的感受**\n\n{d.get('feeling', '')}")
    c2.markdown(f"**🙏 可能的需要**\n\n{d.get('need', '')}")
    st.error(f"**🚫 避免：** {d.get('avoid', '')}")
    st.success(f"**✅ 可以回：** {d.get('reply', '')}")
    st.markdown(f"**💡 理由：** {d.get('why', '')}")
    show_sources(res)


def render_knowledge(res: dict):
    if not res["ok"]:
        st.error(f"模型暫時無法回應：{res['error']}")
    else:
        st.markdown(res["data"]["answer"])
    show_sources(res)


# ---------------------------------------------------------------- 主畫面
st.title("🌉 MindBridge 心橋")
st.caption("RAG × 多 Agent 的精神疾病語言共感學習系統")

tab_home, tab_k, tab_p, tab_r, tab_play = st.tabs(
    ["🏠 自由提問", "📖 知識問答", "👂 視角轉換", "💬 反向翻譯", "🎭 對話演練"])

with tab_home:
    st.markdown("直接輸入你的問題或情境，**Router Agent** 會判斷要交給哪一個 Agent。")
    q = st.text_area("想問什麼？", placeholder="例如：我跟憂鬱的朋友說「加油」，他聽起來會怎麼想？",
                     key="home_q")
    if st.button("送出", type="primary", key="home_go") and q.strip():
        llm.reset_calls()
        if safety_gate(q):
            with st.spinner("Router Agent 判斷中…"):
                r = agents.route(q)
            label = {"knowledge": "📖 Knowledge", "perspective": "👂 Perspective",
                     "reverse": "💬 Reverse", "roleplay": "🎭 Roleplay"}[r["intent"]]
            st.caption(f"🔀 Router → {label} Agent（{r['method']}）")
            if r.get("error"):
                st.warning(f"模型暫時無法回應，已改用規則判斷。錯誤訊息：{r['error']}")
            d = r.get("disorder") or "depression"
            if r["intent"] == "roleplay":
                st.info("想練習對話嗎？請切換到上方「🎭 對話演練」分頁開始。")
            elif r["intent"] == "knowledge":
                with st.spinner("檢索知識庫並回答…"):
                    render_knowledge(agents.knowledge(kb, q))
            else:
                sent = r.get("sentence") or q
                if not r.get("disorder"):
                    st.caption("（沒有指定角色，預設以憂鬱症示範，可到分頁中切換）")
                with st.spinner("分析中…"):
                    if r["intent"] == "perspective":
                        render_perspective(sent, d, agents.perspective(kb, sent, d))
                    else:
                        render_reverse(sent, d, agents.reverse(kb, sent, d))
        show_dev()

with tab_k:
    st.markdown("問任何關於精神疾病或溝通的問題，回答**只根據知識庫**並附上出處。")
    q = text_with_examples("knowledge", "你的問題")
    if st.button("查詢", type="primary", key="k_go") and q.strip():
        llm.reset_calls()
        if safety_gate(q):
            with st.spinner("檢索知識庫並回答…"):
                render_knowledge(agents.knowledge(kb, q))
        show_dev()

with tab_p:
    st.markdown("輸入一句你想對朋友說的話，看看它在對方耳中**可能**變成什麼樣子，以及怎麼說比較好。")
    d = role_picker("p_role")
    s = text_with_examples("perspective", "你想說的話")
    if st.button("轉換視角", type="primary", key="p_go") and s.strip():
        llm.reset_calls()
        if safety_gate(s):
            with st.spinner("Perspective Agent 分析中…"):
                render_perspective(s, d, agents.perspective(kb, s, d))
        show_dev()

with tab_r:
    st.markdown("對方說了一句讓你不知道怎麼回的話？看看背後**可能**的感受和需要。")
    d = role_picker("r_role")
    s = text_with_examples("reverse", "對方說的話")
    if st.button("翻譯", type="primary", key="r_go") and s.strip():
        llm.reset_calls()
        if safety_gate(s):
            with st.spinner("Reverse Agent 分析中…"):
                render_reverse(s, d, agents.reverse(kb, s, d))
        show_dev()

with tab_play:
    sess: agents.RoleplaySession | None = st.session_state.get("play")
    if sess is None:
        st.markdown("和 AI 扮演的「小安」練習對話。**Coach Agent** 會替你的每一句回應評分；"
                    "回應得越支持，小安的**信任度**越高，越願意說出真心話。")
        d = role_picker("play_role")
        sc = st.radio("情境", list(agents.SCENARIOS), format_func=agents.SCENARIOS.get, key="play_sc")
        if st.button("開始演練", type="primary"):
            if not llm.available():
                st.error("需要設定 API Key 才能使用對話演練。")
            else:
                sess = agents.RoleplaySession(kb, d, sc)
                with st.spinner("小安正在輸入…"):
                    sess.start()
                st.session_state.play = sess
                st.session_state.play_done = False
                st.session_state.pop("play_report", None)
                st.rerun()
    else:
        top = st.columns([3, 1])
        top[0].markdown(f"**角色：** {DISORDERS[sess.disorder]}｜**情境：** {sess.scenario}")
        if top[1].button("重新開始"):
            for k in ("play", "play_done", "play_report"):
                st.session_state.pop(k, None)
            st.rerun()
        st.progress(sess.trust / 100, text=f"小安的信任度：{sess.trust}/100")
        for t in sess.turns:
            if t["role"] == "persona":
                st.chat_message("assistant", avatar="🧑").write(t["text"])
            else:
                st.chat_message("user").write(t["text"])
                c = t["coach"]
                st.caption(f"🎯 教練：{'★' * c['score']}{'☆' * (5 - c['score'])}｜"
                           f"👍 {c.get('good', '—')}｜💡 {c.get('tip', '')}"
                           + (f"｜示範：「{c['example']}」" if c.get("example") else ""))
        if not st.session_state.get("play_done"):
            msg = st.chat_input("回覆小安…")
            if msg:
                llm.reset_calls()
                if safety_gate(msg):
                    with st.spinner("教練評分中、小安正在輸入…"):
                        try:
                            sess.respond(msg)
                        except llm.LLMError as e:
                            st.error(f"模型暫時無法回應：{e}")
                    st.rerun()
                else:
                    st.session_state.play_done = True
            if sess.scores() and st.button("結束並看報告"):
                st.session_state.play_done = True
                st.rerun()
        else:
            with st.spinner("產生演練報告…"):
                rep = st.session_state.get("play_report") or sess.report()
                st.session_state.play_report = rep
            st.subheader("📊 演練報告")
            m = st.columns(3)
            m[0].metric("回合數", rep["rounds"])
            m[1].metric("平均分數", f"{rep['avg']} / 5")
            m[2].metric("最終信任度", f"{rep['trust']}/100")
            if rep["scores"]:
                st.bar_chart({"分數": rep["scores"]}, x_label="回合", y_label="教練評分")
            if rep.get("summary"):
                st.markdown(f"**總評：** {rep['summary']}")
                st.markdown("**做得好：**\n" + "\n".join(f"- {x}" for x in rep.get("strengths", [])))
                st.markdown("**可以更好：**\n" + "\n".join(f"- {x}" for x in rep.get("improve", [])))
            if st.button("再練一次"):
                for k in ("play", "play_done", "play_report"):
                    st.session_state.pop(k, None)
                st.rerun()
        show_dev()
