"""LangChain + ChromaDB tabanlı RAG katmanı.

Akış: data/ altındaki .md/.txt/.json/.pdf dosyaları + ürün tablosu (data/crops.py)
      -> bölümleme (chunking) -> embedding -> ChromaDB (kalıcı)
      -> sorgu -> kanıt (Evidence) listesi + kaynak referansları ([1], [2] ...)

Doküman bulunamazsa `rag/seed_data.py` içindeki seed kayıtlarla otomatik indekslenir.

Embedding seçimi (`RAG_EMBEDDINGS` ortam değişkeni):
  * hash        : ağ gerektirmeyen, deterministik n-gram hash embedding (varsayılan fallback)
  * huggingface : çok dilli sentence-transformers modeli (langchain-huggingface gerekir)
  * auto        : huggingface dener, olmazsa hash (varsayılan)
Koleksiyon adı embedding kimliğini içerir; böylece farklı boyutlu vektörler karışmaz.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # Chroma telemetrisini kapat (offline çalışma)

from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from data.crops import CROPS, normalize_crop_key
from data.documents import SUPPORTED_EXT, _infer_crop, load_file
from rag.seed_data import SEED_DOCUMENTS

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_DIRNAME = "vector_db"
DEFAULT_PERSIST_DIR = DATA_DIR / VECTOR_DB_DIRNAME
PDF_EXT = ".pdf"

_TR_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_STOPWORDS = {"ve", "ile", "bir", "bu", "için", "icin", "da", "de", "mi", "ne", "nasıl", "nasil",
              "olan", "olarak", "gibi", "daha", "en", "çok", "cok", "ise", "veya", "hangi", "kaç", "kac"}


# ----------------------------------------------------------------------------
# Embedding
# ----------------------------------------------------------------------------
def _fold(text: str) -> str:
    """Türkçe duyarlı küçük harf + aksan katlama (buğday == bugday)."""
    return text.replace("I", "ı").replace("İ", "i").lower().translate(_TR_FOLD)


def _tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"\w+", _fold(text)) if len(w) > 1]


class HashEmbeddings(Embeddings):
    """Ağ/model indirmesi gerektirmeyen deterministik embedding.

    Kelime + karakter 3-gram özellikleri MD5 ile sabit boyutlu vektöre hash'lenir
    (Türkçe ekler için 3-gram'lar kök eşleşmesini kısmen yakalar). Anlamsal model kadar
    güçlü değildir; MVP, test ve çevrimdışı kullanım içindir.
    """

    def __init__(self, dim: int = 1024):
        if dim < 64:
            raise ValueError("dim >= 64 olmalı")
        self.dim = dim
        self.model_id = f"hash{dim}"

    def _vector(self, text: str) -> List[float]:
        feats: Counter = Counter()
        for w in _tokens(text):
            if w in _STOPWORDS:
                continue
            feats["w:" + w] += 2
            p = f"#{w}#"
            for i in range(len(p) - 2):
                feats["c:" + p[i:i + 3]] += 1
        vec = [0.0] * self.dim
        for f, c in feats.items():
            h = int.from_bytes(hashlib.md5(f.encode("utf-8")).digest()[:8], "little")
            vec[h % self.dim] += (1.0 if (h >> 63) == 0 else -1.0) * (1 + math.log(c))
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vector(text)


def get_embeddings(kind: Optional[str] = None) -> Embeddings:
    kind = (kind or os.getenv("RAG_EMBEDDINGS", "auto")).strip().lower()
    if kind in ("hash", "offline"):
        return HashEmbeddings()
    if kind in ("huggingface", "hf", "auto"):
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            model = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            emb = HuggingFaceEmbeddings(model_name=model)
            emb.embed_query("test")
            return emb
        except Exception as e:  # kurulu değil / model indirilemedi
            if kind != "auto":
                raise
            logger.info("HuggingFace embedding kullanılamadı (%s); HashEmbeddings'e geçiliyor.", e)
        return HashEmbeddings()
    raise ValueError(f"Bilinmeyen RAG_EMBEDDINGS değeri: {kind}")


def embedding_id(emb: Embeddings) -> str:
    raw = getattr(emb, "model_id", None) or getattr(emb, "model_name", None) or type(emb).__name__
    return str(raw).split("/")[-1]


def _collection_name(base: str, emb: Embeddings) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]", "-", f"{base}-{embedding_id(emb)}")[:63].strip("-._")
    return name if len(name) >= 3 else f"col-{name}"


# ----------------------------------------------------------------------------
# Yanıt veri yapıları
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Evidence:
    ref: int                   # yanıtta [ref] olarak atıf
    text: str
    source: str
    section: str
    crop: str
    score: float               # kosinüs benzerliği (1 = aynı)
    chunk_id: str
    page: Optional[int] = None

    @property
    def citation(self) -> str:
        page = f", s.{self.page}" if self.page else ""
        return f"[{self.ref}] {self.source} › {self.section}{page}"


@dataclass
class RAGResponse:
    query: str
    crop: Optional[str]
    evidences: List[Evidence] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidences)

    def citations(self) -> List[str]:
        return [e.citation for e in self.evidences]

    def context(self, max_chars: int = 4000) -> str:
        """LLM istemine eklenecek, atıf numaralı bağlam metni."""
        parts, total = [], 0
        for e in self.evidences:
            block = f"[{e.ref}] ({e.source} › {e.section})\n{e.text.strip()}"
            if total + len(block) > max_chars and parts:
                break
            parts.append(block)
            total += len(block)
        return "\n\n".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {"query": self.query, "crop": self.crop,
                "evidences": [asdict(e) | {"citation": e.citation} for e in self.evidences]}


@dataclass
class RAGAnswer:
    text: str
    citations: List[str]
    response: RAGResponse


@dataclass(frozen=True)
class IndexStats:
    files: int
    documents: int
    chunks_total: int
    chunks_added: int
    chunks_removed: int
    used_seed: bool


# ----------------------------------------------------------------------------
# Doküman yükleme
# ----------------------------------------------------------------------------
def _clean_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Chroma yalnızca str/int/float/bool metadata kabul eder."""
    return {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}


def load_pdf(path: Path) -> List[LCDocument]:
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("pypdf kurulu değil, PDF atlandı: %s", path.name)
        return []
    try:
        reader = PdfReader(str(path))
    except Exception as e:
        logger.warning("PDF okunamadı (%s): %s", path.name, e)
        return []
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(LCDocument(page_content=text, metadata={
                "source": path.name, "crop": _infer_crop(path), "section": f"Sayfa {i}", "page": i}))
    return docs


def _iter_files(data_dir: Path) -> Iterable[Path]:
    for p in sorted(data_dir.rglob("*")):
        rel = p.relative_to(data_dir).parts
        if not p.is_file() or VECTOR_DB_DIRNAME in rel or any(x.startswith((".", "_")) for x in rel):
            continue
        if p.suffix.lower() in SUPPORTED_EXT or p.suffix.lower() == PDF_EXT:
            yield p


def load_file_documents(data_dir: Path) -> tuple[List[LCDocument], int]:
    docs: List[LCDocument] = []
    files = 0
    for p in _iter_files(data_dir):
        try:
            if p.suffix.lower() == PDF_EXT:
                loaded = load_pdf(p)
            else:
                loaded = [LCDocument(page_content=d.text, metadata=dict(d.metadata)) for d in load_file(p)]
        except Exception as e:  # bozuk dosya tüm indekslemeyi durdurmasın
            logger.warning("Dosya atlandı (%s): %s", p.name, e)
            continue
        if loaded:
            files += 1
            docs.extend(loaded)
    return docs, files


def crop_table_documents() -> List[LCDocument]:
    """data/crops.py'deki yapısal parametreleri aranabilir metne çevirir."""
    docs = []
    for c in CROPS.values():
        for s in c.stages:
            n, p, k = s.npk_kg_da
            text = (f"{c.name} - {s.name} evresi: süre yaklaşık {s.duration_days} gün, bitki katsayısı "
                    f"Kc {s.kc}, hedef toprak nemi %{s.moisture_min:g}-%{s.moisture_max:g}. Önerilen saf besin: "
                    f"N {n:g} kg/da, P2O5 {p:g} kg/da, K2O {k:g} kg/da. {s.notes} "
                    f"Toprak EC sınırı {c.ec_max} dS/m, ideal pH {c.ph_range[0]}-{c.ph_range[1]}, "
                    f"kritik nem %{c.critical_moisture:g}.")
            docs.append(LCDocument(page_content=text, metadata={
                "source": "data/crops.py", "crop": c.key, "section": s.name, "stage": s.key}))
    return docs


def seed_documents() -> List[LCDocument]:
    return [LCDocument(page_content=d["text"], metadata={
        "source": d["source"], "crop": d["crop"], "section": d["section"], "is_seed": True})
        for d in SEED_DOCUMENTS]


# ----------------------------------------------------------------------------
# Vektör deposu
# ----------------------------------------------------------------------------
class AgriVectorStore:
    def __init__(self, persist_directory: Optional[str | Path] = DEFAULT_PERSIST_DIR,
                 collection_name: str = "agri_docs", embeddings: Optional[Embeddings] = None,
                 data_dir: str | Path = DATA_DIR, chunk_size: int = 600, chunk_overlap: int = 100):
        if chunk_size < 100 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_size >= 100 ve 0 <= chunk_overlap < chunk_size olmalı")
        self.embeddings = embeddings or get_embeddings()
        self.persist_directory = str(persist_directory) if persist_directory else None
        self.collection_name = _collection_name(collection_name, self.embeddings)
        self.data_dir = Path(data_dir)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""])
        self._store = self._open()

    def _open(self) -> Chroma:
        return Chroma(collection_name=self.collection_name, embedding_function=self.embeddings,
                      persist_directory=self.persist_directory,
                      collection_metadata={"hnsw:space": "cosine"})

    # ---- yönetim ----
    def count(self) -> int:
        return len(self._store.get(include=[])["ids"])

    def reset(self) -> None:
        self._store.delete_collection()
        self._store = self._open()

    def chunk(self, docs: Sequence[LCDocument]) -> List[LCDocument]:
        out: List[LCDocument] = []
        for d in docs:
            for i, piece in enumerate(self.splitter.split_text(d.page_content)):
                meta = _clean_meta({**d.metadata, "chunk_index": i})
                key = f"{meta.get('source')}|{meta.get('section')}|{meta.get('page', '')}|{i}|{piece}"
                meta["chunk_id"] = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
                out.append(LCDocument(page_content=piece, metadata=meta))
        return out

    def index(self, data_dir: Optional[str | Path] = None, include_crop_table: bool = True,
              use_seed_if_empty: bool = True, prune: bool = True,
              include_seed: Optional[bool] = None) -> IndexStats:
        """Korpusu indeksler. İdempotent: yalnızca yeni parçalar eklenir; prune=True ise
        korpustan çıkmış eski parçalar silinir."""
        data_dir = Path(data_dir) if data_dir else self.data_dir
        file_docs, files = load_file_documents(data_dir) if data_dir.is_dir() else ([], 0)
        want_seed = include_crop_table if include_seed is None else bool(include_seed)
        seed_fallback = (not file_docs) and use_seed_if_empty
        used_seed = want_seed or seed_fallback
        docs = list(file_docs)
        if used_seed:
            docs.extend(seed_documents())
            if seed_fallback and not want_seed:
                logger.info("'%s' altında doküman bulunamadı; seed veri indeksleniyor.", data_dir)
        if include_crop_table:
            docs.extend(crop_table_documents())

        chunks = self.chunk(docs)
        unique = {c.metadata["chunk_id"]: c for c in chunks}
        existing = set(self._store.get(include=[])["ids"])
        new_ids = [i for i in unique if i not in existing]
        stale = [i for i in existing if i not in unique] if prune else []

        if stale:
            self._store.delete(ids=stale)
        for start in range(0, len(new_ids), 500):
            batch = new_ids[start:start + 500]
            self._store.add_documents([unique[i] for i in batch], ids=batch)

        return IndexStats(files=files, documents=len(docs), chunks_total=len(unique),
                          chunks_added=len(new_ids), chunks_removed=len(stale), used_seed=used_seed)

    def ensure_indexed(self) -> Optional[IndexStats]:
        return self.index() if self.count() == 0 else None

    # ---- sorgu ----
    def search(self, query: str, k: int = 4, crop: Optional[str] = None,
               min_score: float = 0.0) -> RAGResponse:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query boş olamaz")
        if not isinstance(k, int) or k < 1:
            raise ValueError("k pozitif tam sayı olmalı")
        crop_key = normalize_crop_key(crop) if crop else None
        n = self.count()
        if n == 0:
            return RAGResponse(query=query, crop=crop_key)
        flt = {"crop": {"$in": [crop_key, "genel"]}} if crop_key else None
        hits = self._store.similarity_search_with_score(query, k=min(k, n), filter=flt)

        evidences: List[Evidence] = []
        for doc, distance in hits:
            score = max(-1.0, min(1.0, 1.0 - float(distance)))
            if score < min_score:
                continue
            m = doc.metadata
            evidences.append(Evidence(
                ref=len(evidences) + 1, text=doc.page_content, source=str(m.get("source", "?")),
                section=str(m.get("section", "")), crop=str(m.get("crop", "genel")),
                score=round(score, 4), chunk_id=str(m.get("chunk_id", "")),
                page=int(m["page"]) if isinstance(m.get("page"), (int, float)) else None))
        return RAGResponse(query=query, crop=crop_key, evidences=evidences)

    def answer(self, query: str, crop: Optional[str] = None, k: int = 4,
               max_sentences: int = 3) -> RAGAnswer:
        """LLM'siz, çıkarımsal (extractive) yanıt: sorguyla en çok örtüşen cümleler + [ref] atıfları.
        FAZ 3'te LLM yanıtı için `search().context()` kullanılacak; bu fonksiyon fallback'tir."""
        resp = self.search(query, k=k, crop=crop)
        if not resp.has_evidence:
            return RAGAnswer("Bilgi tabanında bu soruyla ilgili kanıt bulunamadı.", [], resp)
        q = {t for t in _tokens(query) if t not in _STOPWORDS}
        scored = []
        for e in resp.evidences:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", e.text):
                sent = sent.strip()
                if len(sent) < 20:
                    continue
                st = set(_tokens(sent))
                overlap = sum(1 for t in q if t in st or any(s.startswith(t[:5]) for s in st if len(t) >= 5))
                scored.append((overlap, e.score, sent, e.ref))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked = [s for s in scored if s[0] > 0][:max_sentences] or scored[:1]
        used = sorted({ref for *_, ref in picked})
        text = " ".join(f"{sent} [{ref}]" for _, _, sent, ref in picked)
        cites = [e.citation for e in resp.evidences if e.ref in used]
        return RAGAnswer(text=text, citations=cites, response=resp)


_default_store: Optional[AgriVectorStore] = None


def get_vector_store() -> AgriVectorStore:
    """Uygulama genelinde paylaşılan, gerekiyorsa otomatik indekslenen depo."""
    global _default_store
    if _default_store is None:
        _default_store = AgriVectorStore()
        _default_store.ensure_indexed()
    return _default_store


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    vs = AgriVectorStore()
    print(vs.index())
    q = " ".join(sys.argv[1:]) or "domates çiçeklenme döneminde sulama nasıl yapılmalı"
    ans = vs.answer(q)
    print("\n", ans.text, "\n")
    print("\n".join(ans.citations))
