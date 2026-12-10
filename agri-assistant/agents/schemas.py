"""Ajanların Pydantic şemaları (yapılandırılmış çıktılar).

İki tür şema vardır:
* *Assessment / Guidance*: ajanın nihai çıktısı. Sayısal alanlar her zaman deterministik
  kural/hesap katmanından gelir.
* *Narrative*: LLM'den `with_structured_output` ile istenen dar şema. LLM yalnızca yorum,
  özet ve kaynaklı öneri üretir; sayıları değiştiremez (halüsinasyona karşı koruma).
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

GeneratedBy = Literal["llm", "rule"]
Severity = Literal["dusuk", "orta", "yuksek"]
RiskCode = Literal["HEAT_STRESS", "FROST", "LOW_TEMP_POLLINATION", "HEAVY_RAIN", "HIGH_WIND", "HIGH_ET", "DIGER"]
Level = Literal["dusuk", "normal", "yuksek"]


class _Model(BaseModel):
    """İç çıktı şemaları (bilinmeyen alan reddedilir). LLM'e verilen Narrative şemaları düz
    BaseModel'dir; bazı sağlayıcılar (Gemini) 'additionalProperties' içeren şemayı kabul etmez."""
    model_config = ConfigDict(extra="forbid")


# ----------------------------------------------------------------------------
# İklim Ajanı
# ----------------------------------------------------------------------------
class RiskFlag(_Model):
    code: RiskCode
    severity: Severity
    message: str


class ClimateAssessment(_Model):
    data_source: str
    is_fallback_data: bool
    temp_min_c: float
    temp_max_c: float
    humidity_mean: float = Field(ge=0, le=100)
    wind_2m_ms: float = Field(ge=0)
    rain_forecast_mm: float = Field(ge=0)
    effective_rain_mm: float = Field(ge=0)
    et0_mm: float = Field(ge=0, le=30)
    et0_method: str
    risks: List[RiskFlag] = Field(default_factory=list)
    postpone_fertilization: bool = False
    irrigation_timing: str
    summary: str
    generated_by: GeneratedBy = "rule"
    notes: List[str] = Field(default_factory=list)

    def risk_codes(self) -> List[str]:
        return [r.code for r in self.risks]


class ClimateNarrative(BaseModel):
    """LLM çıktısı: iklim yorumu."""
    summary: str = Field(description="Çiftçiye yönelik 2-3 cümlelik Türkçe iklim özeti ve tarımsal etkisi")
    irrigation_timing: str = Field(description="Sulama için önerilen zaman dilimi ve kısa gerekçesi")
    additional_risks: List[str] = Field(default_factory=list, max_length=5,
                                        description="Kural listesinde olmayan ek riskler (yoksa boş)")


# ----------------------------------------------------------------------------
# Sensör Analiz Ajanı
# ----------------------------------------------------------------------------
class SensorReading(BaseModel):
    """Ham sensör okuması doğrulayıcı (fiziksel sınırlar)."""
    model_config = ConfigDict(extra="ignore")
    timestamp: Optional[datetime] = None
    moisture: float = Field(ge=0, le=100)
    n: float = Field(ge=0)
    p: float = Field(ge=0)
    k: float = Field(ge=0)
    ec: float = Field(ge=0, le=50)
    ph: float = Field(ge=0, le=14)
    temp: Optional[float] = Field(default=None, ge=-40, le=70)


class ParameterStatus(_Model):
    name: str
    value: float
    unit: str
    status: Level
    target: str


class SensorAssessment(_Model):
    crop: str
    stage: str
    reading_count: int = Field(ge=0)
    latest_timestamp: Optional[datetime] = None
    moisture_pct: float = Field(ge=0, le=100)
    moisture_trend_pct_per_day: float
    water_status: Literal["kritik", "dusuk", "yeterli", "fazla"]
    hours_to_critical: Optional[float] = None
    n_ppm: float = Field(ge=0)
    p_ppm: float = Field(ge=0)
    k_ppm: float = Field(ge=0)
    ec_ds_m: float = Field(ge=0)
    ph: float = Field(ge=0, le=14)
    parameters: List[ParameterStatus] = Field(default_factory=list)
    anomalies: List[str] = Field(default_factory=list)
    data_quality: Literal["iyi", "supheli"]
    summary: str
    generated_by: GeneratedBy = "rule"
    notes: List[str] = Field(default_factory=list)

    def low_parameters(self) -> List[str]:
        return [p.name for p in self.parameters if p.status == "dusuk"]

    def high_parameters(self) -> List[str]:
        return [p.name for p in self.parameters if p.status == "yuksek"]


class SensorNarrative(BaseModel):
    """LLM çıktısı: sensör yorumu."""
    summary: str = Field(description="Toprak durumunun 2-3 cümlelik Türkçe yorumu")
    possible_causes: List[str] = Field(default_factory=list, max_length=5,
                                       description="Anomali veya eksiklikler için olası nedenler")


# ----------------------------------------------------------------------------
# RAG Ajanı
# ----------------------------------------------------------------------------
class GuidancePoint(BaseModel):
    topic: Literal["sulama", "gubreleme", "risk", "genel"]
    text: str = Field(description="Kaynağa dayanan kısa öneri; sayısal doz içermez")
    citations: List[int] = Field(default_factory=list, description="Dayanılan kaynak numaraları, ör. [1, 3]")


class AgronomicGuidance(_Model):
    queries: List[str] = Field(default_factory=list)
    points: List[GuidancePoint] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list, description="sources[i] -> [i+1] atfı")
    summary: str = ""
    generated_by: GeneratedBy = "rule"
    notes: List[str] = Field(default_factory=list)

    def citations_for(self, topic: str) -> List[int]:
        return sorted({c for p in self.points if p.topic == topic for c in p.citations})


class GuidanceNarrative(BaseModel):
    """LLM çıktısı: kaynaklı zirai öneriler."""
    summary: str = Field(description="Durumun ve önerilerin 2-3 cümlelik Türkçe özeti")
    points: List[GuidancePoint] = Field(max_length=8)
