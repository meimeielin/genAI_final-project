"""
RAG 檢索
- 知識庫：knowledge/*.md，依「## 小節」切塊，每塊保留文件標題與小節名稱作為引用來源
- 混合檢索（hybrid）：語意相似度（Gemini Embedding）× 0.7 + 關鍵字相似度（中文 bigram TF-IDF）× 0.3
  · Embedding 擅長同義改寫（「他一直說抱歉」↔「過度罪惡感」）
  · TF-IDF 擅長專有名詞（「妄想」「幻覺」）
- 沒有 API Key 或 Embedding 失敗時，自動退回純 TF-IDF，系統仍可運作
"""
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import config, llm

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"
CACHE_DIR = Path(__file__).parent / ".cache"

DISORDER_FILES = {
    "depression": "depression.md",
    "gad": "gad.md",
    "bipolar": "bipolar.md",
    "schizophrenia": "schizophrenia.md",
}


@dataclass
class Chunk:
    doc: str
    title: str
    section: str
    text: str

    @property
    def cite(self) -> str:
        return f"{self.title} › {self.section}"


@dataclass
class Hit:
    score: float
    chunk: Chunk
    detail: dict = field(default_factory=dict)


def _tokens(text: str) -> list[str]:
    text = re.sub(r"\s+", "", text.lower())
    words = re.findall(r"[a-z0-9]+", text)
    han = re.sub(r"[^\u4e00-\u9fff]", "", text)
    return words + [han[i:i + 2] for i in range(len(han) - 1)] + list(han)


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1
    nb = math.sqrt(sum(y * y for y in b)) or 1
    return dot / (na * nb)


class KnowledgeBase:
    def __init__(self, folder: Path = KNOWLEDGE_DIR, use_embeddings: bool = True):
        self.chunks: list[Chunk] = []
        for path in sorted(Path(folder).glob("*.md")):
            self._load(path)
        self._build_tfidf()
        self.emb: list[list[float]] | None = None
        self.mode = "tfidf"
        self.embed_error = ""
        if use_embeddings and llm.available():
            try:
                self.emb = self._load_embeddings()
                self.mode = "hybrid"
            except Exception as e:  # 額度用完、網路問題等 → 退回關鍵字檢索
                self.embed_error = str(e)[:200]

    # ---------- 載入與切塊 ----------
    def _load(self, path: Path):
        title, section, buf = path.stem, "概要", []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                if buf:
                    self.chunks.append(Chunk(path.name, title, section, "\n".join(buf)))
                section, buf = line[3:].strip(), []
            elif line.strip():
                buf.append(line.strip())
        if buf:
            self.chunks.append(Chunk(path.name, title, section, "\n".join(buf)))

    # ---------- 關鍵字（TF-IDF） ----------
    def _build_tfidf(self):
        tfs = [Counter(_tokens(c.title + c.section + c.text)) for c in self.chunks]
        df = Counter(t for tf in tfs for t in tf)
        n = len(self.chunks)
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}
        self.tfidf = [self._vec(tf) for tf in tfs]

    def _vec(self, tf: Counter) -> dict:
        v = {t: c * self.idf.get(t, 0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {t: x / norm for t, x in v.items()}

    def _tfidf_scores(self, query: str) -> list[float]:
        q = self._vec(Counter(_tokens(query)))
        return [sum(w * vec.get(t, 0) for t, w in q.items()) for vec in self.tfidf]

    # ---------- 語意（Embedding） ----------
    def _texts(self) -> list[str]:
        return [f"{c.title}｜{c.section}\n{c.text}" for c in self.chunks]

    def _load_embeddings(self) -> list[list[float]]:
        texts = self._texts()
        key = hashlib.md5((config.EMBED_MODEL + "".join(texts)).encode()).hexdigest()[:12]
        cache = CACHE_DIR / f"emb_{key}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        vectors = llm.embed(texts)
        try:
            CACHE_DIR.mkdir(exist_ok=True)
            cache.write_text(json.dumps(vectors))
        except OSError:
            pass
        return vectors

    # ---------- 檢索 ----------
    def search(self, query: str, k: int = 3, disorder: str | None = None,
               mode: str | None = None) -> list[Hit]:
        mode = mode or self.mode
        kw = self._tfidf_scores(query)
        sem = [0.0] * len(self.chunks)
        if mode in ("hybrid", "embedding") and self.emb:
            try:
                qv = llm.embed([query])[0]
                sem = [_cos(qv, v) for v in self.emb]
            except Exception:
                mode = "tfidf"
        elif mode != "tfidf":
            mode = "tfidf"

        hits = []
        for i, chunk in enumerate(self.chunks):
            if mode == "hybrid":
                score = 0.7 * sem[i] + 0.3 * kw[i]
            elif mode == "embedding":
                score = sem[i]
            else:
                score = kw[i]
            boost = 0.0
            if disorder:  # 指定角色時，偏好該疾病文件與共通文件
                if chunk.doc == DISORDER_FILES.get(disorder):
                    boost = 0.15
                elif chunk.doc in DISORDER_FILES.values():
                    boost = -0.15
            hits.append(Hit(score + boost, chunk,
                            {"語意": round(sem[i], 3), "關鍵字": round(kw[i], 3), "加權": boost}))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i + 1}] {h.chunk.cite}\n{h.chunk.text}" for i, h in enumerate(hits))
