"""Ajan temel sınıfı: önce deterministik çıktı, sonra (varsa) LLM zenginleştirmesi.

Akış:
    baseline = kural tabanlı çıktı (her zaman hesaplanır)
    LLM varsa: ChatPromptTemplate | llm.with_structured_output(NarrativeSchema)
        -> doğrulanmış Narrative -> merge(baseline, narrative)
    Herhangi bir hata (anahtar yok, ağ yok, şema hatası, guardrail) -> baseline döner.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Generic, Optional, Type, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

logger = logging.getLogger(__name__)

OutT = TypeVar("OutT", bound=BaseModel)
NarrT = TypeVar("NarrT", bound=BaseModel)

COMMON_RULES = (
    "Sen BST207 Otonom Gübreleme ve Sulama Asistanı'nın bir alt ajanısın. Türkçe yanıt ver. "
    "Sana verilen sayısal değerleri değiştirme ve yeni sayısal doz uydurma; doz hesabı deterministik "
    "hesaplayıcıya aittir. Emin olmadığın bilgiyi ekleme."
)


class BaseAgent(Generic[OutT]):
    name: str = "base"
    system_prompt: str = COMMON_RULES

    def __init__(self, llm: Optional[Any] = None):
        self.llm = llm

    @property
    def llm_enabled(self) -> bool:
        return self.llm is not None

    def _invoke_llm(self, schema: Type[NarrT], payload: dict) -> NarrT:
        prompt = ChatPromptTemplate.from_messages([("system", self.system_prompt), ("human", "{payload}")])
        chain = prompt | self.llm.with_structured_output(schema)
        out = chain.invoke({"payload": json.dumps(payload, ensure_ascii=False, default=str, indent=1)})
        if isinstance(out, dict):
            out = schema.model_validate(out)
        if not isinstance(out, schema):
            raise TypeError(f"LLM beklenmeyen tip döndürdü: {type(out).__name__}")
        return out

    def _enrich(self, baseline: OutT, schema: Type[NarrT], payload: dict,
                merge: Callable[[OutT, NarrT], OutT]) -> OutT:
        if not self.llm_enabled:
            return baseline
        try:
            narrative = self._invoke_llm(schema, payload)
            merged = merge(baseline, narrative)
            # birleştirilmiş çıktıyı şemaya karşı yeniden doğrula
            return type(baseline).model_validate(merged.model_dump() | {"generated_by": "llm"})
        except Exception as e:
            logger.warning("%s: LLM başarısız, kural tabanlı çıktı kullanılıyor (%s)", self.name, e)
            notes = list(getattr(baseline, "notes", [])) + [
                f"LLM kullanılamadı ({type(e).__name__}); kural tabanlı çıktı."]
            return baseline.model_copy(update={"notes": notes})
