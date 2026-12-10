"""Zirai rehber doküman yükleme altyapısı (FAZ 2 RAG için girdi hazırlar).

.md / .txt / .json dosyalarını okur, başlıklara göre bölümlere ayırır ve
metadata ile (ürün, kaynak, bölüm) `Document` listesi döndürür.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

GUIDES_DIR = Path(__file__).resolve().parent / "guides"
SUPPORTED_EXT = {".md", ".txt", ".json"}


@dataclass
class Document:
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


def _infer_crop(path: Path) -> str:
    n = path.stem.lower()
    for key in ("domates", "bugday", "buğday"):
        if key in n:
            return "bugday" if key.startswith("bu") else key
    return "genel"


def _split_markdown(text: str) -> List[tuple]:
    """(başlık, içerik) listesi; `##` seviyesinde bölünür."""
    parts, title, buf = [], "Giriş", []
    for line in text.splitlines():
        m = re.match(r"^#{1,2}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                parts.append((title, "\n".join(buf).strip()))
            title, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        parts.append((title, "\n".join(buf).strip()))
    return parts


def load_file(path: Union[str, Path]) -> List[Document]:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXT:
        raise ValueError(f"Desteklenmeyen dosya türü: {path.suffix}")
    raw = path.read_text(encoding="utf-8")
    crop = _infer_crop(path)
    base = {"source": path.name, "crop": crop}
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        items = data if isinstance(data, list) else [data]
        return [
            Document(text=str(i.get("text", i)) if isinstance(i, dict) else str(i),
                     metadata={**base, "section": str(i.get("title", idx)) if isinstance(i, dict) else str(idx)})
            for idx, i in enumerate(items)
        ]
    sections = _split_markdown(raw) if path.suffix.lower() == ".md" else [("Metin", raw.strip())]
    return [Document(text=f"{t}\n{c}", metadata={**base, "section": t}) for t, c in sections if c]


def load_directory(directory: Optional[Union[str, Path]] = None, crop: Optional[str] = None) -> List[Document]:
    """Klasördeki tüm desteklenen dosyaları yükler; crop verilirse filtreler ('genel' dokümanlar dahil)."""
    directory = Path(directory) if directory else GUIDES_DIR
    if not directory.is_dir():
        raise FileNotFoundError(f"Klasör bulunamadı: {directory}")
    docs: List[Document] = []
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() in SUPPORTED_EXT:
            docs.extend(load_file(p))
    if crop:
        docs = [d for d in docs if d.metadata["crop"] in (crop, "genel")]
    return docs
