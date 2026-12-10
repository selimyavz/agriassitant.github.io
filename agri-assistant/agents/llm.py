"""LLM fabrikası. Anahtar/paket yoksa None döner -> ajanlar kural tabanlı çalışır.

Ortam değişkenleri:
  LLM_PROVIDER = auto | google | openai | none   (varsayılan auto)
  LLM_MODEL    = model adı (ör. gemini-2.5-flash, gpt-4o-mini)
  GOOGLE_API_KEY / OPENAI_API_KEY
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)


def get_llm(provider: Optional[str] = None, model: Optional[str] = None,
            temperature: float = 0.0, timeout: float = 30.0) -> Optional[Any]:
    provider = (provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    if provider in ("none", "off", "rule", ""):
        return None

    if provider in ("auto", "google", "gemini") and os.getenv("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            return ChatGoogleGenerativeAI(model=model or os.getenv("LLM_MODEL", "gemini-2.5-flash"),
                                          temperature=temperature, timeout=timeout, max_retries=1)
        except Exception as e:
            logger.warning("Gemini LLM oluşturulamadı: %s", e)

    if provider in ("auto", "openai") and os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=model or os.getenv("LLM_MODEL", "gpt-4o-mini"),
                              temperature=temperature, timeout=timeout, max_retries=1)
        except Exception as e:
            logger.warning("OpenAI LLM oluşturulamadı: %s", e)

    logger.info("LLM yapılandırılmadı; ajanlar kural tabanlı modda çalışacak.")
    return None
