from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from .docx_utils import read_docx_text
from .llm import LLMConfig, embeddings_create


@dataclass(frozen=True)
class GoldDoc:
    path: Path
    paragraphs: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def _split_long_text(text: str, max_chars: int = 2800, overlap_chars: int = 300) -> list[str]:
    t = (text or "").strip()
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]
    chunks: list[str] = []
    step = max(1, max_chars - overlap_chars)
    start = 0
    while start < len(t):
        end = min(len(t), start + max_chars)
        s = t[start:end].strip()
        if s:
            chunks.append(s)
        if end >= len(t):
            break
        start += step
    return chunks


def _embed_texts(config: LLMConfig, texts: list[str], batch_size: int = 10) -> np.ndarray:
    cleaned = [x.strip() for x in texts if (x or "").strip()]
    if not cleaned:
        return np.zeros((0, 0), dtype=np.float32)
    effective_batch_size = max(1, min(int(batch_size), 10))
    rows: list[list[float]] = []
    for i in range(0, len(cleaned), effective_batch_size):
        batch = cleaned[i : i + effective_batch_size]
        emb = embeddings_create(config, batch)
        rows.extend(emb)
    return np.asarray(rows, dtype=np.float32)


def _embed_long_texts(config: LLMConfig, texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    vectors: list[np.ndarray] = []
    for text in texts:
        pieces = _split_long_text(text)
        if not pieces:
            vectors.append(np.zeros((1,), dtype=np.float32))
            continue
        mat = _embed_texts(config, pieces, batch_size=10)
        if mat.size == 0:
            vectors.append(np.zeros((1,), dtype=np.float32))
            continue
        mean_vec = mat.mean(axis=0)
        vectors.append(mean_vec.astype(np.float32))
    first_dim = max(v.shape[0] for v in vectors)
    padded: list[np.ndarray] = []
    for v in vectors:
        if v.shape[0] == first_dim:
            padded.append(v)
            continue
        p = np.zeros((first_dim,), dtype=np.float32)
        p[: v.shape[0]] = v
        padded.append(p)
    return np.vstack(padded)


class GoldKnowledgeBase:
    def __init__(self, gold_dir: str | Path, llm: LLMConfig):
        self.gold_dir = Path(gold_dir)
        self.docs: list[GoldDoc] = []
        self.llm = llm
        self._paragraph_meta: list[tuple[int, int]] = []
        self._paragraph_embeddings: np.ndarray | None = None

        for fp in sorted(self.gold_dir.glob("*.docx")):
            doc = read_docx_text(fp)
            self.docs.append(GoldDoc(path=fp, paragraphs=doc.paragraphs))

        if not self.docs:
            raise FileNotFoundError(f"未在 {self.gold_dir} 找到任何 .docx 金标准文件")
        doc_embeddings = _embed_long_texts(self.llm, [d.text for d in self.docs])
        if doc_embeddings.size == 0:
            raise RuntimeError("金标准文档Embedding为空，无法检索")
        self._doc_embeddings = _l2_normalize(doc_embeddings)

    def most_similar(self, query: str, top_k: int = 1) -> list[GoldDoc]:
        q = _embed_long_texts(self.llm, [query])
        if q.size == 0:
            return self.docs[:top_k]
        q = _l2_normalize(q)
        sims = q @ self._doc_embeddings.T
        sims = sims[0]
        idx = np.argsort(-sims)[:top_k]
        return [self.docs[int(i)] for i in idx]

    def retrieve_paragraphs(self, query: str, top_k: int = 12) -> list[tuple[GoldDoc, str, float]]:
        if self._paragraph_embeddings is None:
            corpus: list[str] = []
            meta: list[tuple[int, int]] = []
            for di, d in enumerate(self.docs):
                for pi, p in enumerate(d.paragraphs):
                    if not p.strip():
                        continue
                    corpus.append(p)
                    meta.append((di, pi))
            if not corpus:
                return []
            self._paragraph_meta = meta
            para_mat = _embed_texts(self.llm, corpus, batch_size=10)
            if para_mat.size == 0:
                return []
            self._paragraph_embeddings = _l2_normalize(para_mat)

        q = _embed_long_texts(self.llm, [query])
        if q.size == 0:
            return []
        q = _l2_normalize(q)
        sims = q @ self._paragraph_embeddings.T
        sims = sims[0]
        idx = np.argsort(-sims)[:top_k]

        out: list[tuple[GoldDoc, str, float]] = []
        for i in idx:
            di, pi = self._paragraph_meta[int(i)]
            out.append((self.docs[di], self.docs[di].paragraphs[pi], float(sims[int(i)])))
        return out


@dataclass(frozen=True)
class ReferenceChunk:
    path: Path
    chunk_id: int
    text: str


def _pdf_text_cache_path(path: Path) -> Path:
    return path.with_suffix(".ocr.txt")


def _read_cached_pdf_text(path: Path) -> str:
    cache_path = _pdf_text_cache_path(path)
    if not cache_path.exists():
        return ""
    try:
        if cache_path.stat().st_mtime < path.stat().st_mtime:
            return ""
        return cache_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _write_cached_pdf_text(path: Path, text: str) -> None:
    cleaned = (text or "").strip()
    if not cleaned:
        return
    cache_path = _pdf_text_cache_path(path)
    cache_path.write_text(cleaned, encoding="utf-8")


def _pdf_page_count(path: Path) -> int:
    try:
        r = subprocess.run(
            ["pdfinfo", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError("未找到 pdfinfo（poppler-utils），无法获取 PDF 页数") from e
    except subprocess.CalledProcessError as e:
        msg = (e.stderr or e.stdout or "").strip()
        raise RuntimeError(f"pdfinfo 解析失败：{path.name}；{msg[:300]}") from e
    m = re.search(r"^Pages:\s+(\d+)\s*$", r.stdout or "", flags=re.MULTILINE)
    if not m:
        raise RuntimeError(f"无法从 pdfinfo 输出中解析页数：{path.name}")
    return int(m.group(1))


def _ocr_pdf_to_text(path: Path, dpi: int = 180) -> str:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as e:
        raise RuntimeError(
            "PDF 原生文本提取为空，且未安装 rapidocr-onnxruntime，无法对扫描版 PDF 执行 OCR"
        ) from e

    if not shutil.which("pdftoppm"):
        raise RuntimeError("PDF 原生文本提取为空，且未找到 pdftoppm（poppler-utils），无法执行 OCR")

    engine = RapidOCR()
    page_count = _pdf_page_count(path)
    pages: list[str] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for page_num in range(1, page_count + 1):
            prefix = tmp_path / f"page-{page_num:04d}"
            try:
                subprocess.run(
                    [
                        "pdftoppm",
                        "-f",
                        str(page_num),
                        "-l",
                        str(page_num),
                        "-r",
                        str(dpi),
                        "-png",
                        str(path),
                        str(prefix),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                msg = (e.stderr or e.stdout or "").strip()
                raise RuntimeError(f"pdftoppm 渲染失败：{path.name} 第 {page_num} 页；{msg[:300]}") from e
            image_paths = sorted(tmp_path.glob(f"{prefix.name}-*.png"))
            if not image_paths:
                continue
            image_path = image_paths[0]
            result, _ = engine(str(image_path))
            lines: list[str] = []
            if result:
                for item in result:
                    if not item or len(item) < 2:
                        continue
                    text = str(item[1]).strip()
                    if text:
                        lines.append(text)
            try:
                image_path.unlink()
            except OSError:
                pass
            if lines:
                pages.append("\n".join(lines))
    return "\n\n".join(pages).strip()


def _pdf_to_text(path: Path) -> str:
    cached = _read_cached_pdf_text(path)
    if cached:
        return cached
    try:
        r = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", "-nopgbrk", "-layout", str(path), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError("未找到 pdftotext（poppler-utils），无法解析 references 中的 PDF") from e
    except subprocess.CalledProcessError as e:
        msg = (e.stderr or e.stdout or "").strip()
        raise RuntimeError(f"pdftotext 解析失败：{path.name}；{msg[:300]}") from e
    text = (r.stdout or "").replace("\x00", "").strip()
    if text:
        return text
    text = _ocr_pdf_to_text(path)
    _write_cached_pdf_text(path, text)
    return text


def _chunk_text(text: str, chunk_chars: int = 900, overlap_chars: int = 120, max_chunks: int = 350) -> list[str]:
    t = (text or "").strip()
    if not t:
        return []
    t = "\n".join([x.rstrip() for x in t.splitlines() if x.strip()])
    if not t:
        return []
    chunks: list[str] = []
    step = max(1, chunk_chars - overlap_chars)
    start = 0
    while start < len(t) and len(chunks) < max_chunks:
        end = min(len(t), start + chunk_chars)
        s = t[start:end].strip()
        if s:
            chunks.append(s)
        start += step
    return chunks


class ReferenceKnowledgeBase:
    def __init__(self, references_dir: str | Path, llm: LLMConfig):
        self.references_dir = Path(references_dir)
        self.chunks: list[ReferenceChunk] = []
        self.llm = llm

        pdfs = sorted(self.references_dir.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"未在 {self.references_dir} 找到任何 PDF 参考资料")

        for fp in pdfs:
            raw = _pdf_to_text(fp)
            if not raw:
                continue
            chunks = _chunk_text(raw)
            for i, c in enumerate(chunks):
                self.chunks.append(ReferenceChunk(path=fp, chunk_id=i, text=c))

        if not self.chunks:
            raise RuntimeError(f"{self.references_dir} 中 PDF 均未解析出可用文本")
        chunk_embeddings = _embed_texts(self.llm, [c.text for c in self.chunks], batch_size=10)
        if chunk_embeddings.size == 0:
            raise RuntimeError("参考资料Embedding为空，无法检索")
        self._chunk_embeddings = _l2_normalize(chunk_embeddings)

    def retrieve_chunks(self, query: str, top_k: int = 6) -> list[tuple[ReferenceChunk, float]]:
        q = _embed_long_texts(self.llm, [query])
        if q.size == 0:
            return []
        q = _l2_normalize(q)
        sims = q @ self._chunk_embeddings.T
        sims = sims[0]
        idx = np.argsort(-sims)[:top_k]
        out: list[tuple[ReferenceChunk, float]] = []
        for i in idx:
            score = float(sims[int(i)])
            out.append((self.chunks[int(i)], score))
        return out
