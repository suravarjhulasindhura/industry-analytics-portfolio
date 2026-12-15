"""Retrieval-Augmented Generation (RAG) over the Amazon S3 Developer Guide.

Pipeline: markdown docs -> cleaned, heading-aware chunks -> retrievers (BM25, TF-IDF,
dense word-vector embeddings, hybrid fusion) -> grounded answer with citations
(extractive offline, or an LLM when an API key is set).
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# ----------------------------------------------------------------------------- loading & cleaning
_ESC = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>])")
_ANCHOR = re.compile(r"<a name=\"[^\"]*\"></a>")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")


_CODE = re.compile(r"```.*?```", re.S)


def clean(text: str, drop_code: bool = True) -> str:
    """Strip markdown anchors, links and escapes; drop code blocks so SDK samples don't swamp search."""
    if drop_code:
        text = _CODE.sub(" ", text)
    text = _ANCHOR.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _ESC.sub(r"\1", text)
    return text


def load_docs(doc_dir: str | Path, drop_code: bool = True) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(doc_dir).glob("*.md")):
        if path.name in {"index.md", "WhatsNew.md", "doc-history.md"}:
            continue
        raw = path.read_text(encoding="utf-8", errors="ignore")
        text = clean(raw, drop_code)
        title = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
        rows.append({"doc_id": path.name, "title": title, "text": text})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- chunking
@dataclass
class Chunk:
    chunk_id: int
    doc_id: str
    title: str
    section: str
    text: str


def chunk_by_heading(docs: pd.DataFrame, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    """Split each page at markdown headings, then cap long sections with an overlapping window.
    The page title and section heading are prepended so each chunk is self-describing."""
    chunks: list[Chunk] = []
    for d in docs.itertuples():
        parts = re.split(r"(?m)^(#{1,6} .*)$", d.text)
        section = d.title
        buf = parts[0]
        pieces = [(section, buf)]
        for i in range(1, len(parts), 2):
            pieces.append((parts[i].lstrip("# ").strip(), parts[i + 1] if i + 1 < len(parts) else ""))
        for sec, body in pieces:
            words = body.split()
            if len(words) < 8:
                continue
            step = max_words - overlap
            for start in range(0, max(len(words) - overlap, 1), step):
                piece = " ".join(words[start : start + max_words])
                text = f"{d.title}. {sec}. {piece}" if sec != d.title else f"{d.title}. {piece}"
                chunks.append(Chunk(len(chunks), d.doc_id, d.title, sec, text))
    return chunks


def chunk_fixed(docs: pd.DataFrame, size: int = 220, overlap: int = 40) -> list[Chunk]:
    """Baseline: fixed-size word windows that ignore document structure."""
    chunks: list[Chunk] = []
    for d in docs.itertuples():
        words = d.text.split()
        for start in range(0, max(len(words) - overlap, 1), size - overlap):
            chunks.append(Chunk(len(chunks), d.doc_id, d.title, "", " ".join(words[start : start + size])))
    return chunks


# ----------------------------------------------------------------------------- retrievers
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


class BM25Retriever:
    """Okapi BM25 keyword search. With title_weight > 0 it also scores a separate index of
    page titles + section headings (a simple field boost, like search engines use)."""

    name = "BM25 (keyword)"

    def __init__(self, chunks: list[Chunk], title_weight: float = 0.0):
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.title_weight = title_weight
        if title_weight:
            self.title_bm25 = BM25Okapi([tokenize(f"{c.title} {c.section}") or ["_"] for c in chunks])
            self.name = "BM25 + title boost"

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        s = self.bm25.get_scores(q)
        if self.title_weight:
            s = s + self.title_weight * self.title_bm25.get_scores(q)
        return s


class TfidfRetriever:
    name = "TF-IDF (keyword)"

    def __init__(self, chunks: list[Chunk]):
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
        self.X = self.vec.fit_transform([c.text for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        return (self.X @ self.vec.transform([query]).T).toarray().ravel()


class DenseRetriever:
    """Semantic retrieval with IDF-weighted average of 300-d GloVe-style word vectors (spaCy
    en_core_web_md). Captures synonyms that keyword search misses (e.g. 'delete' ~ 'remove')."""

    name = "Dense (word embeddings)"

    def __init__(self, chunks: list[Chunk], nlp=None):
        import spacy

        self.nlp = nlp or spacy.load("en_core_web_md", disable=["parser", "ner", "tagger", "lemmatizer", "attribute_ruler"])
        self.idf = TfidfVectorizer(stop_words="english").fit([c.text for c in chunks])
        self.vocab_idf = dict(zip(self.idf.get_feature_names_out(), self.idf.idf_))
        self.E = np.vstack([self.embed(c.text) for c in chunks])

    def embed(self, text: str) -> np.ndarray:
        vecs, weights = [], []
        for tok in tokenize(text):
            lex = self.nlp.vocab[tok]
            if lex.has_vector:
                vecs.append(lex.vector)
                weights.append(self.vocab_idf.get(tok, 1.0))
        if not vecs:
            return np.zeros(self.nlp.vocab.vectors.shape[1], dtype=np.float32)
        v = np.average(np.vstack(vecs), axis=0, weights=weights)
        return v / (np.linalg.norm(v) + 1e-9)

    def scores(self, query: str) -> np.ndarray:
        return self.E @ self.embed(query)


class HybridRetriever:
    """Reciprocal Rank Fusion (RRF) of several retrievers: robust because it combines ranks,
    not raw scores that live on different scales."""

    def __init__(self, retrievers, k: int = 60, weights=None, name="Hybrid (BM25 + dense, RRF)"):
        self.retrievers, self.k, self.name = retrievers, k, name
        self.weights = weights or [1.0] * len(retrievers)

    def scores(self, query: str) -> np.ndarray:
        total = None
        for r, w in zip(self.retrievers, self.weights):
            ranks = np.empty_like(order := np.argsort(-r.scores(query)))
            ranks[order] = np.arange(len(order))
            s = w / (self.k + ranks + 1)
            total = s if total is None else total + s
        return total


class QueryExpansionRetriever:
    """Pseudo-relevance feedback (RM3-style): add the most frequent terms from the top-ranked
    chunks to the query and search again. Helps when users word things differently from the docs."""

    def __init__(self, base: BM25Retriever, chunks: list[Chunk], fb_docs: int = 3, fb_terms: int = 8, weight: float = 0.3):
        self.base, self.chunks, self.fb_docs, self.fb_terms, self.weight = base, chunks, fb_docs, fb_terms, weight
        self.name = "BM25 + query expansion"

    def scores(self, query: str) -> np.ndarray:
        from collections import Counter

        s0 = self.base.scores(query)
        counts = Counter()
        for i in np.argsort(-s0)[: self.fb_docs]:
            counts.update(tokenize(self.chunks[i].text))
        q = set(tokenize(query))
        expansion = [t for t, _ in counts.most_common(50) if t not in q][: self.fb_terms]
        return s0 + self.weight * self.base.bm25.get_scores(expansion)


def search(retriever, chunks: list[Chunk], query: str, k: int = 5) -> list[tuple[Chunk, float]]:
    s = retriever.scores(query)
    top = np.argsort(-s)[:k]
    return [(chunks[i], float(s[i])) for i in top]


# ----------------------------------------------------------------------------- evaluation
def evaluate(retriever, chunks: list[Chunk], questions: pd.DataFrame, ks=(1, 3, 5, 10)) -> dict:
    """Page-level retrieval metrics: a hit is any retrieved chunk from an acceptable page."""
    hits = {k: [] for k in ks}
    rr, latency = [], []
    for q in questions.itertuples():
        gold = set(q.relevant_docs.split(";"))
        t0 = time.perf_counter()
        s = retriever.scores(q.question)
        order = np.argsort(-s)[: max(ks) * 5]
        latency.append((time.perf_counter() - t0) * 1000)
        pages, seen = [], set()
        for i in order:  # de-duplicate to a ranked list of pages
            if chunks[i].doc_id not in seen:
                seen.add(chunks[i].doc_id)
                pages.append(chunks[i].doc_id)
        first = next((r for r, p in enumerate(pages, 1) if p in gold), None)
        rr.append(1 / first if first else 0.0)
        for k in ks:
            hits[k].append(first is not None and first <= k)
    out = {f"Hit@{k}": float(np.mean(v)) for k, v in hits.items()}
    out["MRR"] = float(np.mean(rr))
    out["ms/query"] = float(np.mean(latency))
    return out


def bootstrap_ci(per_question: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [rng.choice(per_question, len(per_question)).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def hit_vector(retriever, chunks, questions, k=5) -> np.ndarray:
    res = []
    for q in questions.itertuples():
        gold = set(q.relevant_docs.split(";"))
        order = np.argsort(-retriever.scores(q.question))
        pages = list(dict.fromkeys(chunks[i].doc_id for i in order[: k * 5]))[:k]
        res.append(any(p in gold for p in pages))
    return np.array(res, dtype=float)


# ----------------------------------------------------------------------------- answer generation
PROMPT = """You are a support assistant for Amazon S3. Answer the question using ONLY the context.
Cite sources as [1], [2] after the sentences they support. If the context does not contain the
answer, say you don't know.

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    ctx = "\n\n".join(f"[{i}] ({c.doc_id} | {c.section or c.title}) {c.text}" for i, (c, _) in enumerate(hits, 1))
    return PROMPT.format(context=ctx, question=question)


def extractive_answer(question: str, hits: list[tuple[Chunk, float]], n_sentences: int = 3) -> str:
    """Offline fallback: rank sentences by question-term overlap, weighted toward higher-ranked
    chunks, and return the best few with citations. An LLM gives far more fluent answers."""
    q = set(tokenize(question))
    cands, seen = [], set()
    for i, (c, _) in enumerate(hits, 1):
        body = c.text.split(". ", 2)[-1] if c.section else c.text.split(". ", 1)[-1]  # drop title prefix
        for sent in re.split(r"(?<=[.!?])\s+", body):
            sent = sent.strip()
            symbols = sum(ch in "{}[]()=;$|<>" for ch in sent)
            if not (8 <= len(sent.split()) <= 50) or symbols > 3 or sent in seen or not sent[0].isupper():
                continue
            seen.add(sent)
            overlap = len(q & set(tokenize(sent)))
            cands.append((overlap / i**0.5, sent, i))
    cands.sort(key=lambda x: -x[0])
    picked = [c for c in cands if c[0] > 0][:n_sentences]
    return " ".join(f"{s} [{i}]" for _, s, i in picked) if picked else "I don't know based on the documentation."


def dedupe_hits(hits: list[tuple[Chunk, float]], k: int) -> list[tuple[Chunk, float]]:
    """Keep the best chunk per page so the context covers k different pages."""
    out, pages = [], set()
    for c, s in hits:
        if c.doc_id not in pages:
            pages.add(c.doc_id)
            out.append((c, s))
        if len(out) == k:
            break
    return out


def answer(question: str, retriever, chunks: list[Chunk], k: int = 4) -> dict:
    """Retrieve, then generate with Claude or OpenAI if an API key is set; otherwise answer extractively."""
    hits = dedupe_hits(search(retriever, chunks, question, k * 5), k)
    prompt = build_prompt(question, hits)
    text, engine = None, "extractive (offline)"
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic

        msg = anthropic.Anthropic().messages.create(
            model=os.getenv("RAG_MODEL", "claude-sonnet-4-5"), max_tokens=400, messages=[{"role": "user", "content": prompt}]
        )
        text, engine = msg.content[0].text, "Anthropic API"
    elif os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        resp = OpenAI().chat.completions.create(
            model=os.getenv("RAG_MODEL", "gpt-4o-mini"), messages=[{"role": "user", "content": prompt}], temperature=0
        )
        text, engine = resp.choices[0].message.content, "OpenAI API"
    if text is None:
        text = extractive_answer(question, hits)
    sources = [f"[{i}] {c.title} ({c.doc_id})" for i, (c, _) in enumerate(hits, 1)]
    return {"answer": text, "sources": sources, "engine": engine}
