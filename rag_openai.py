from __future__ import annotations

import os
import re
import json
import tempfile
import asyncio
import logging
import logging.handlers
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse, unquote

import aiohttp
import fitz  # PyMuPDF
import numpy as np
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import AsyncOpenAI
from openai import APIError, BadRequestError, RateLimitError, NotFoundError

# Optional dependencies
try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

# Optional HTML parsing
try:
    from bs4 import BeautifulSoup  # type: ignore
    BS4_AVAILABLE = True
except Exception:
    BeautifulSoup = None  # type: ignore
    BS4_AVAILABLE = False

load_dotenv()

DATA_DIR = os.path.join(os.getcwd(), "data")
LOG_DIR = os.path.join(DATA_DIR, "logs")
SEEN_URLS_PATH = os.path.join(DATA_DIR, "seen_urls.json")
QUESTION_SET_PATH = os.path.join(DATA_DIR, "question_set.json")
SEEN_QUESTIONS_PATH = os.path.join(DATA_DIR, "seen_questions.json")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger("rag")
if not logger.handlers:
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    try:
        fh = logging.handlers.RotatingFileHandler(os.path.join(LOG_DIR, "app.log"), maxBytes=5_000_000, backupCount=3)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception:
        pass


def _sha1(text: str) -> str:
    import hashlib
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def _load_json_dict(path: str) -> Dict[str, object]:
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
                return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    return {}


def _save_json_dict(path: str, data: Dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _load_seen_urls() -> Set[str]:
    if os.path.isfile(SEEN_URLS_PATH):
        try:
            with open(SEEN_URLS_PATH, "r", encoding="utf-8") as f:
                return set(json.load(f) or [])
        except Exception:
            return set()
    return set()


def _save_seen_urls(urls: Set[str]) -> None:
    with open(SEEN_URLS_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted(urls), f, ensure_ascii=False, indent=2)


SEEN_URLS = _load_seen_urls()


@dataclass
class RetrievedChunk:
    text: str
    score: float
    metadata: Dict[str, object]


class RAGOpenAI:
    SYSTEM_PROMPT = (
        "You are a helpful assistant. Prefer retrieved context. If needed, you may ask to use tools. "
        "Always answer in the same language as the user's question."
    )

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        top_k: int = 6,
        embed_batch_size: int = 64,
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        concurrency: int = 8,
        api_key: Optional[str] = None,
        backend: str | None = None,
    ) -> None:
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        self.client = AsyncOpenAI(api_key=api_key)
        self.system_prompt = self.SYSTEM_PROMPT
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.top_k = int(top_k)
        self.embed_batch_size = int(embed_batch_size)
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        self.concurrency = int(concurrency)

        self.local_store_dir = os.path.join(DATA_DIR, "local_index")
        os.makedirs(self.local_store_dir, exist_ok=True)

        self.use_faiss = FAISS_AVAILABLE
        self.faiss_use_gpu = False
        if self.use_faiss:
            try:
                n_gpus = getattr(faiss, "get_num_gpus", lambda: 0)()
                self.faiss_use_gpu = bool(n_gpus and n_gpus > 0)
            except Exception:
                self.faiss_use_gpu = False
        logger.info(f"FAISS available={self.use_faiss}; GPU={self.faiss_use_gpu}")
        logger.info(f"LLM={self.llm_model}; EMB={self.embedding_model}")

        # Persistence: only seen urls/questions
        self.question_set = {k: list(v) for k, v in _load_json_dict(QUESTION_SET_PATH).items()}
        self.seen_questions = {k: list(v) for k, v in _load_json_dict(SEEN_QUESTIONS_PATH).items()}
        self._meta_cache: Dict[str, List[Dict[str, object]]] = {}

    # ---------- Utilities ----------
    @staticmethod
    def _normalize_question(q: str) -> str:
        return re.sub(r"\s+", " ", (q or "").strip().lower())

    def _namespace_for_url(self, url: str) -> str:
        return _sha1(url)[:16]

    @staticmethod
    def _clean_text(text: str) -> str:
        import unicodedata
        s = unicodedata.normalize("NFC", str(text or ""))
        s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        s = re.sub(r"[\u0000-\u001F\u007F-\u009F]", " ", s)  # control chars
        s = re.sub(r"[\u200B-\u200D\u2060\uFEFF]", "", s)    # zero-width
        s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'").replace("•", " - ")
        s = re.sub(r"\s*,\s*", ", ", s)
        s = re.sub(r"\s*([\-–—])\s*", r"\1", s)
        s = re.sub(r"\s*:\s*", ": ", s)
        s = re.sub(r"\s+", " ", s)
        return s.strip()

    # ---------- Download & Extract ----------
    def _get_file_extension_from_url(self, url: str) -> str:
        parsed = urlparse(url)
        path = unquote(parsed.path or "")
        return path.rsplit(".", 1)[-1].lower() if "." in path else "pdf"

    async def _download_file(self, url: str) -> Tuple[str, str, str]:
        if os.path.isfile(url):
            ext = url.rsplit(".", 1)[-1].lower() if "." in url else "pdf"
            return url, ext, "application/octet-stream"
        ext = self._get_file_extension_from_url(url)
        fd, tmp = tempfile.mkstemp(suffix=f".{ext}")
        os.close(fd)
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "").lower()
                content = await resp.read()
        with open(tmp, "wb") as f:
            f.write(content)
        return tmp, ext, content_type

    async def _extract_text_from_pdf(self, file_path: str) -> List[Tuple[str, Dict[str, object]]]:
        out: List[Tuple[str, Dict[str, object]]] = []
        doc = fitz.open(file_path)
        meta = doc.metadata or {}
        for i in range(len(doc)):
            page = doc.load_page(i)
            txt = self._clean_text(page.get_text("text"))
            if txt:
                out.append((txt, {"page": i + 1, "pdf_meta": meta}))
        doc.close()
        return out if out else [("", {})]

    async def _extract_text_from_html_file(self, file_path: str) -> List[Tuple[str, Dict[str, object]]]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()
        if BS4_AVAILABLE and "<" in html:
            try:
                soup = BeautifulSoup(html, "lxml")  # type: ignore
            except Exception:
                soup = BeautifulSoup(html, "html.parser")  # type: ignore
            for tag in soup(["script", "style", "noscript"]):
                tag.extract()
            txt = soup.get_text(separator=" ", strip=True)
        else:
            txt = html
        return [(self._clean_text(txt), {"source": "html"})]

    async def _extract_text(self, file_path: str, file_ext: str) -> List[Tuple[str, Dict[str, object]]]:
        if file_ext in ("html", "htm"):
            return await self._extract_text_from_html_file(file_path)
        if file_ext == "pdf":
            return await self._extract_text_from_pdf(file_path)
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return [(self._clean_text(f.read()), {})]

    # ---------- Chunking ----------
    def _split_and_tag(self, texts_with_meta: List[Tuple[str, Dict[str, object]]]) -> List[Dict[str, object]]:
        docs: List[Dict[str, object]] = []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        for text, meta in texts_with_meta:
            if not text:
                continue
            splits = splitter.split_text(text)
            total = max(1, len(splits))
            third = max(1, total // 3)
            for i, chunk in enumerate(splits):
                section = "beginning" if i < third else ("middle" if i < 2 * third else "end")
                docs.append({"text": chunk, "metadata": {**meta, "section": section}})
        return docs

    # ---------- Embeddings ----------
    async def _embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        max_retries = 5
        backoff = 1.0
        for attempt in range(1, max_retries + 1):
            try:
                resp = await self.client.embeddings.create(model=self.embedding_model, input=list(texts))
                return [d.embedding for d in resp.data]
            except (RateLimitError, APIError):
                if attempt == max_retries:
                    raise
                jitter = (np.random.rand() - 0.5) * 0.5
                await asyncio.sleep(backoff + jitter)
                backoff = min(backoff * 2, 30.0)
        resp = await self.client.embeddings.create(model=self.embedding_model, input=list(texts))
        return [d.embedding for d in resp.data]

    async def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        batches = [texts[i:i + self.embed_batch_size] for i in range(0, len(texts), self.embed_batch_size)]
        sem = asyncio.Semaphore(self.concurrency)
        async def run(batch: List[str]) -> List[List[float]]:
            async with sem:
                return await self._embed_batch(batch)
        results = await asyncio.gather(*(run(b) for b in batches))
        return [v for part in results for v in part]

    # ---------- Indexing ----------
    async def _doc_exists(self, url: str) -> bool:
        ns = self._namespace_for_url(url)
        meta_path = os.path.join(self.local_store_dir, f"{ns}.meta.json")
        if self.use_faiss:
            idx_path = os.path.join(self.local_store_dir, f"{ns}.index")
            return os.path.isfile(meta_path) and os.path.isfile(idx_path)
        return os.path.isfile(meta_path)

    async def _upload_local(self, url: str, docs: List[Dict[str, object]]) -> None:
        ns = self._namespace_for_url(url)
        texts = [d["text"] for d in docs]
        vectors = np.array(await self._embed_texts(texts), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
        vectors = vectors / norms

        meta = [{"text": t, **docs[i]["metadata"], "url": url, "chunk_index": i} for i, t in enumerate(texts)]
        meta_path = os.path.join(self.local_store_dir, f"{ns}.meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

        # Invalidate in-memory caches
        self._meta_cache[ns] = meta

        if self.use_faiss:
            dim = vectors.shape[1]
            cpu_index = faiss.IndexFlatIP(dim)
            try:
                if self.faiss_use_gpu:
                    res = faiss.StandardGpuResources()
                    gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                    gpu_index.add(vectors)
                    index_to_save = faiss.index_gpu_to_cpu(gpu_index)
                else:
                    cpu_index.add(vectors)
                    index_to_save = cpu_index
            except Exception:
                cpu_index.add(vectors)
                index_to_save = cpu_index
            idx_path = os.path.join(self.local_store_dir, f"{ns}.index")
            faiss.write_index(index_to_save, idx_path)
        else:
            npy_path = os.path.join(self.local_store_dir, f"{ns}.npy")
            np.save(npy_path, vectors)

    async def ensure_vector_store_for_url(self, url: str) -> None:
        if url not in SEEN_URLS:
            SEEN_URLS.add(url)
            _save_seen_urls(SEEN_URLS)
        if await self._doc_exists(url):
            return
        file_path, ext, content_type = await self._download_file(url)
        try:
            texts = await self._extract_text(file_path, "html" if "text/html" in content_type else ext)
            if not texts or all(not (t or "").strip() for t, _ in texts):
                # HTML fallback fetch
                try:
                    async with aiohttp.ClientSession() as session:
                        async with session.get(url) as resp:
                            resp.raise_for_status()
                            html = await resp.text(errors="ignore")
                    if BS4_AVAILABLE:
                        try:
                            soup = BeautifulSoup(html, "lxml")  # type: ignore
                        except Exception:
                            soup = BeautifulSoup(html, "html.parser")  # type: ignore
                        for tag in soup(["script", "style", "noscript"]):
                            tag.extract()
                        text = soup.get_text(separator=" ", strip=True)
                    else:
                        text = html
                    texts = [(self._clean_text(text), {"source": "html"})]
                except Exception as e:
                    logger.warning(f"HTML fallback failed: {e}")
            docs = self._split_and_tag(texts)
            await self._upload_local(url, docs)
            logger.info(f"Indexed {url} with {len(docs)} chunks")
        finally:
            try:
                if not os.path.isfile(url) and os.path.isfile(file_path):
                    os.remove(file_path)
            except Exception:
                pass

    # ---------- Retrieval ----------
    async def _query_local(self, url: str, query: str, section: Optional[str], top_k: int) -> List[RetrievedChunk]:
        ns = self._namespace_for_url(url)
        meta_path = os.path.join(self.local_store_dir, f"{ns}.meta.json")
        if not os.path.isfile(meta_path):
            return []
        if ns in self._meta_cache:
            meta = self._meta_cache[ns]
        else:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self._meta_cache[ns] = meta

        qvec = np.array((await self._embed_texts([query]))[0], dtype=np.float32)
        qvec = qvec / (np.linalg.norm(qvec) + 1e-8)

        chunks: List[RetrievedChunk] = []
        if self.use_faiss:
            idx_path = os.path.join(self.local_store_dir, f"{ns}.index")
            if not os.path.isfile(idx_path):
                return []
            cpu_index = faiss.read_index(idx_path)
            q = qvec.reshape(1, -1)
            try:
                if self.faiss_use_gpu:
                    res = faiss.StandardGpuResources()
                    gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                    scores, ids = gpu_index.search(q, max(top_k, 50))
                else:
                    scores, ids = cpu_index.search(q, max(top_k, 50))
            except Exception:
                scores, ids = cpu_index.search(q, max(top_k, 50))
            order, sc = ids[0], scores[0]
            for i, s in zip(order.tolist(), sc.tolist()):
                if i < 0 or i >= len(meta):
                    continue
                md = meta[i]
                if section and md.get("section") != section:
                    continue
                dense = float(max(0.0, min(1.0, s)))
                chunks.append(RetrievedChunk(text=md.get("text", ""), score=dense, metadata=md))
            chunks.sort(key=lambda c: c.score, reverse=True)
            return chunks[:top_k]
        else:
            npy_path = os.path.join(self.local_store_dir, f"{ns}.npy")
            if not os.path.isfile(npy_path):
                return []
            vectors = np.load(npy_path)
            sims = vectors @ qvec
            order = np.argsort(-sims)
            for i in order.tolist():
                md = meta[i]
                if section and md.get("section") != section:
                    continue
                dense = float(max(0.0, min(1.0, sims[i])))
                chunks.append(RetrievedChunk(text=md.get("text", ""), score=dense, metadata=md))
                if len(chunks) >= top_k:
                    break
            return chunks

    # ---------- Section heuristic ----------
    async def _analyze_section(self, question: str) -> Optional[str]:
        q = (question or "").lower()
        if any(k in q for k in ["introduction", "overview", "start", "definition", "what is"]):
            return "beginning"
        if any(k in q for k in ["conclusion", "end", "summary", "finally"]):
            return "end"
        return "middle"

    # ---------- Tool calling ----------
    def _tools_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "retrieve",
                    "description": "Retrieve top-k relevant context chunks for a question from the given document URL.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Document URL (PDF/HTML) to search"},
                            "question": {"type": "string", "description": "User question"},
                            "top_k": {"type": "integer", "description": "Number of chunks to return", "default": self.top_k}
                        },
                        "required": ["url", "question"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_url",
                    "description": "Fetch and extract plain text from a URL (HTML only).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "URL to fetch"}
                        },
                        "required": ["url"]
                    }
                }
            }
        ]

    async def _call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        if name == "retrieve":
            url = arguments.get("url", "")
            question = arguments.get("question", "")
            top_k = int(arguments.get("top_k", self.top_k))
            await self.ensure_vector_store_for_url(url)
            section = await self._analyze_section(question)
            chunks = await self._query_local(url, question, section, top_k)
            ctx = "\n\n".join([c.text for c in chunks if c.text])
            citations = [{"page": c.metadata.get("page"), "chunk_index": c.metadata.get("chunk_index"), "score": c.score} for c in chunks]
            return json.dumps({"context": ctx, "citations": citations}, ensure_ascii=False)
        if name == "fetch_url":
            url = arguments.get("url", "")
            try:
                tmp, ext, content_type = await self._download_file(url)
                if "text/html" in content_type or ext in ("html", "htm"):
                    txt = (await self._extract_text_from_html_file(tmp))[0][0]
                else:
                    txt = ""
                try:
                    if os.path.isfile(tmp) and not os.path.isfile(url):
                        os.remove(tmp)
                except Exception:
                    pass
                return json.dumps({"text": txt[:4000]}, ensure_ascii=False)
            except Exception as e:
                return json.dumps({"error": str(e)}, ensure_ascii=False)
        return json.dumps({"error": f"Unknown tool {name}"})

    async def _chat_with_tools(self, scope_url: str, question: str) -> Optional[str]:
        same_lang_note = "Answer in the same language as the question."
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": (
                "Prefer the retrieved Context via tools. If not available, you may use general knowledge.\n"
                f"Document URL: {scope_url}\n"
                f"Question: {question}\n"
                "Use the retrieve tool first with the provided Document URL.\n"
                f"{same_lang_note}"
            )},
        ]
        tools = self._tools_schema()

        for _ in range(2):
            try:
                resp = await self.client.chat.completions.create(
                    model=self.llm_model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0,
                    max_tokens=256,
                )
            except (BadRequestError, NotFoundError):
                # Model might be unavailable; fallback once.
                try:
                    resp = await self.client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=messages,
                        tools=tools,
                        tool_choice="auto",
                        temperature=0,
                        max_tokens=256,
                    )
                except Exception:
                    return None
            except (RateLimitError, APIError):
                return None
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [tc.model_dump() for tc in tool_calls]})
                for tc in tool_calls:
                    name = tc.function.name
                    args = json.loads(tc.function.arguments or "{}")
                    result = await self._call_tool(name, args)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "name": name, "content": result})
                continue
            return (msg.content or "").strip()
        return None

    # ---------- Public API ----------
    async def process_and_index(self, url: str) -> None:
        await self.ensure_vector_store_for_url(url)

    async def search(self, url: str, query: str, top_k: int = 5, section: Optional[str] = None) -> List[RetrievedChunk]:
        await self.ensure_vector_store_for_url(url)
        return await self._query_local(url, query, section, top_k)

    async def _answer_one(self, url: str, question: str) -> str:
        ans = await self._chat_with_tools(url, question)
        if ans:
            return ans

        section = await self._analyze_section(question)
        chunks = await self._query_local(url, question, section, self.top_k)
        context = "\n\n".join([c.text for c in chunks if c.text][: self.top_k]) or "No context available."
        lang_line = "Answer in the same language as the question."
        user_msg = (
            "Prefer the provided Context. If not sufficient, be brief and say you don't have enough information.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n{lang_line}"
        )
        try:
            resp = await self.client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user_msg}],
                temperature=0,
                max_tokens=256,
            )
            return (resp.choices[0].message.content or "").strip()
        except (BadRequestError, NotFoundError):
            try:
                resp = await self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user_msg}],
                    temperature=0,
                    max_tokens=256,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception:
                return ""
        except Exception:
            return ""

    async def answer_questions(self, questions: List[str], scope_url: Optional[str] = None) -> List[str]:
        if not scope_url:
            raise ValueError("scope_url must be provided")
        await self.ensure_vector_store_for_url(scope_url)
        norm = self._normalize_question
        answers: List[str] = [""] * len(questions)

        qset = set(self.question_set.get(scope_url, []))
        seen_set = set(self.seen_questions.get(scope_url, []))

        for q in questions:
            qset.add(norm(q)); seen_set.add(norm(q))
        self.question_set[scope_url] = sorted(qset)
        _save_json_dict(QUESTION_SET_PATH, self.question_set)
        self.seen_questions[scope_url] = sorted(seen_set)
        _save_json_dict(SEEN_QUESTIONS_PATH, self.seen_questions)

        sem = asyncio.Semaphore(self.concurrency)
        async def run_one(i: int, q: str) -> None:
            async with sem:
                answers[i] = await self._answer_one(scope_url, q)

        await asyncio.gather(*(run_one(i, q) for i, q in enumerate(questions)))
        return answers

    async def store_known_answers(self, scope_url: str, qa_pairs: List[Tuple[str, str]]) -> None:
        if not scope_url:
            raise ValueError("scope_url must be provided")
        try:
            await self.ensure_vector_store_for_url(scope_url)
        except Exception:
            pass
        qset = set(self.question_set.get(scope_url, []))
        seen_set = set(self.seen_questions.get(scope_url, []))
        for q, _a in qa_pairs:
            nq = self._normalize_question(q)
            qset.add(nq); seen_set.add(nq)
        self.question_set[scope_url] = sorted(qset)
        self.seen_questions[scope_url] = sorted(seen_set)
        _save_json_dict(QUESTION_SET_PATH, self.question_set)
        _save_json_dict(SEEN_QUESTIONS_PATH, self.seen_questions)

    async def verify_all_seen_urls_vectorized(self, ensure: bool = True) -> Dict[str, bool]:
        results: Dict[str, bool] = {}
        for url in sorted(SEEN_URLS):
            present = await self._doc_exists(url)
            results[url] = present
            if ensure and not present:
                try:
                    await self.ensure_vector_store_for_url(url)
                    results[url] = await self._doc_exists(url)
                except Exception as e:
                    logger.error(f"Indexing failed for {url}: {e}")
        return results

