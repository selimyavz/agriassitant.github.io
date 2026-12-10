"""FAZ 3 testleri: ajanlar (kural tabanlı + sahte LLM), guardrail'ler ve uçtan uca pipeline.

Ağ/LLM gerektirmez. Gerçek ChromaDB ile entegrasyon testi, paket kuruluysa çalışır.
Çalıştırma: proje kökünden `python -m pytest tests -q`
"""
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Optional

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import ClimateAgent, RAGAgent, SensorAgent
from agents.schemas import (ClimateAssessment, ClimateNarrative, GuidanceNarrative, GuidancePoint,
                            SensorNarrative)
from data.logger import LogStore
from tools.iot_mock import SoilSensorSimulator
from tools.weather import MockWeatherProvider, WeatherService
from workflow.pipeline import AgriPipeline, FieldConfig, SimulatedSensorSource, StaticSensorSource
from workflow.report import STEP_ORDER, DailyReport

LAT, DOY = 40.19, 196


# ----------------------------------------------------------------------------
# Test yardımcıları
# ----------------------------------------------------------------------------
class FakeLLM:
    """LangChain chat modelinin `with_structured_output` arayüzünü taklit eder."""

    def __init__(self, outputs: dict):
        self.outputs = outputs
        self.calls: List[str] = []

    def with_structured_output(self, schema):
        def run(prompt_value):
            self.calls.append(schema.__name__)
            out = self.outputs[schema]
            if isinstance(out, Exception):
                raise out
            return out
        return run


@dataclass(frozen=True)
class FakeEvidence:
    ref: int
    text: str
    source: str
    section: str
    chunk_id: str
    crop: str = "domates"
    score: float = 0.9
    page: Optional[int] = None

    @property
    def citation(self) -> str:
        return f"[{self.ref}] {self.source} › {self.section}"


@dataclass
class FakeResponse:
    evidences: list = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidences)


@dataclass
class FakeAnswer:
    text: str
    citations: list
    response: FakeResponse


class FakeStore:
    """AgriVectorStore.answer() taklidi: her sorguya iki kanıt (biri ortak) döndürür."""

    def __init__(self, empty: bool = False):
        self.empty, self.queries = empty, []

    def answer(self, query, crop=None, k=3, max_sentences=2):
        self.queries.append(query)
        if self.empty:
            return FakeAnswer("yok", [], FakeResponse())
        ev = [FakeEvidence(1, "Ortak bilgi.", "rehber.md", "Genel", "shared"),
              FakeEvidence(2, f"{query} hakkında bilgi.", "rehber.md", query[:20], f"id-{len(self.queries)}")]
        return FakeAnswer(f"{query} için öneri [2]. Ortak öneri [1].", [], FakeResponse(ev))


def weather(**kw) -> WeatherService:
    return WeatherService(providers=[MockWeatherProvider(**kw)])


def climate_inputs(**kw):
    svc = weather(**kw)
    return svc.get_current(), svc.get_forecast(hours=24)


def readings(start_m=30.0, slope_per_h=-0.3, n=24, npk=(40.0, 20.0, 150.0), ec=1.2, ph=6.5):
    t0 = datetime(2026, 7, 1)
    return [{"timestamp": t0 + timedelta(hours=i), "moisture": start_m + slope_per_h * i,
             "n": npk[0], "p": npk[1], "k": npk[2], "ec": ec, "ph": ph, "temp": 25.0} for i in range(n)]


# ----------------------------------------------------------------------------
# İklim Ajanı
# ----------------------------------------------------------------------------
def test_climate_rule_based_risks():
    agent = ClimateAgent(llm=None)
    hot = agent.run(*climate_inputs(base_temp=30, amp=8, humidity=35), "domates", "ciceklenme", LAT, DOY)
    assert hot.generated_by == "rule" and hot.et0_mm > 0
    assert "HEAT_STRESS" in hot.risk_codes() and hot.irrigation_timing.startswith("Sabah")
    assert not hot.postpone_fertilization

    rainy = agent.run(*climate_inputs(base_temp=18, amp=4, humidity=85, rain_mm=3), "domates", "gelisim", LAT, DOY)
    assert rainy.rain_forecast_mm == pytest.approx(24.0)
    assert "HEAVY_RAIN" in rainy.risk_codes() and rainy.postpone_fertilization

    cold = agent.run(*climate_inputs(base_temp=12, amp=5), "domates", "ciceklenme", LAT, DOY)
    assert "LOW_TEMP_POLLINATION" in cold.risk_codes()

    # buğdayda başaklanma döneminde ısı eşiği daha düşük (30 °C)
    wheat = agent.run(*climate_inputs(base_temp=24, amp=8), "bugday", "ciceklenme", LAT, DOY)
    assert "HEAT_STRESS" in wheat.risk_codes()


def test_climate_llm_enrichment_keeps_numbers():
    inputs = climate_inputs(base_temp=30, amp=8, humidity=35)
    rule = ClimateAgent(None).run(*inputs, "domates", "ciceklenme", LAT, DOY)
    llm = FakeLLM({ClimateNarrative: ClimateNarrative(summary="LLM özeti", irrigation_timing="Gece yarısı",
                                                      additional_risks=["Kırmızı örümcek riski"])})
    out = ClimateAgent(llm).run(*inputs, "domates", "ciceklenme", LAT, DOY)
    assert out.generated_by == "llm" and out.summary == "LLM özeti"
    assert out.et0_mm == rule.et0_mm and out.temp_max_c == rule.temp_max_c   # sayılar değişmez
    assert "DIGER" in out.risk_codes() and llm.calls == ["ClimateNarrative"]


def test_climate_llm_failure_falls_back():
    inputs = climate_inputs()
    out = ClimateAgent(FakeLLM({ClimateNarrative: ConnectionError("ağ yok")})).run(*inputs, "domates", "gelisim", LAT, DOY)
    assert out.generated_by == "rule" and any("LLM kullanılamadı" in n for n in out.notes)


def test_schema_validation():
    with pytest.raises(ValidationError):
        ClimateAssessment(data_source="x", is_fallback_data=False, temp_min_c=1, temp_max_c=2, humidity_mean=150,
                          wind_2m_ms=1, rain_forecast_mm=0, effective_rain_mm=0, et0_mm=3, et0_method="x",
                          irrigation_timing="x", summary="x")
    with pytest.raises(ValidationError):
        GuidancePoint(topic="bilinmeyen", text="x")


# ----------------------------------------------------------------------------
# Sensör Analiz Ajanı
# ----------------------------------------------------------------------------
def test_sensor_dry_trend_and_nutrients():
    a = SensorAgent(None).run(readings(start_m=32, slope_per_h=-0.5, npk=(15, 20, 150)), "domates", "ciceklenme")
    assert a.water_status in ("kritik", "dusuk") and a.moisture_trend_pct_per_day == pytest.approx(-12, abs=0.1)
    assert "N" in a.low_parameters() and a.data_quality == "iyi" and a.reading_count == 24

    ok = SensorAgent(None).run(readings(start_m=36, slope_per_h=-0.05), "domates", "ciceklenme")
    assert ok.water_status == "yeterli" and ok.hours_to_critical is not None and ok.hours_to_critical > 100


def test_sensor_anomalies_and_validation():
    data = readings(start_m=30, slope_per_h=0.0)                  # donmuş sensör
    data.append({"timestamp": datetime(2026, 7, 2), "moisture": 150, "n": 1, "p": 1, "k": 1, "ec": 1, "ph": 6})
    a = SensorAgent(None).run(data, "bugday", "gelisim")
    assert a.reading_count == 24 and a.data_quality == "supheli"
    assert any("geçersiz" in x for x in a.anomalies) and any("donmuş" in x for x in a.anomalies)

    salty = SensorAgent(None).run(readings(ec=2.4, ph=7.9), "domates", "gelisim")
    assert "EC" in salty.high_parameters() and "pH" in salty.high_parameters()
    with pytest.raises(ValueError):
        SensorAgent(None).run([], "domates", "gelisim")


def test_sensor_llm_enrichment():
    llm = FakeLLM({SensorNarrative: SensorNarrative(summary="Toprak kuru.", possible_causes=["Yüksek ET"])})
    a = SensorAgent(llm).run(readings(), "domates", "gelisim")
    assert a.generated_by == "llm" and a.summary == "Toprak kuru." and any("Yüksek ET" in n for n in a.notes)


# ----------------------------------------------------------------------------
# RAG Ajanı
# ----------------------------------------------------------------------------
def test_rag_agent_rule_based_with_global_citations():
    store = FakeStore()
    climate = ClimateAgent(None).run(*climate_inputs(base_temp=30, amp=8, humidity=35), "domates", "ciceklenme", LAT, DOY)
    sensor = SensorAgent(None).run(readings(start_m=24, npk=(10, 20, 150)), "domates", "ciceklenme")
    g = RAGAgent(store, llm=None).run("domates", "ciceklenme", climate, sensor)
    assert g.generated_by == "rule"
    assert len(g.queries) >= 3                                    # sulama, gübreleme, risk
    assert "azot" in g.queries[1] and "su stresi" in g.queries[0]
    # ortak kanıt tek numara alır, numaralar 1..len(sources)
    assert sum(1 for s in g.sources if "Genel" in s) == 1
    refs = {c for p in g.points for c in p.citations}
    assert refs and refs <= set(range(1, len(g.sources) + 1))
    assert g.citations_for("sulama")


def test_rag_agent_without_store_or_evidence():
    g = RAGAgent(None).run("bugday", "gelisim")
    assert not g.points and g.notes
    llm = FakeLLM({GuidanceNarrative: GuidanceNarrative(summary="x", points=[])})
    g2 = RAGAgent(FakeStore(empty=True), llm).run("bugday", "gelisim")
    assert not g2.points and llm.calls == []                      # kanıt yoksa LLM çağrılmaz


def test_rag_agent_llm_grounding_guardrail():
    good = GuidancePoint(topic="sulama", text="Düzenli sulayın.", citations=[1, 99])
    fake = GuidancePoint(topic="genel", text="Uydurma bilgi.", citations=[42])
    llm = FakeLLM({GuidanceNarrative: GuidanceNarrative(summary="LLM", points=[good, fake])})
    g = RAGAgent(FakeStore(), llm).run("domates", "ciceklenme")
    assert g.generated_by == "llm" and len(g.points) == 1
    assert g.points[0].citations == [1] and any("elendi" in n for n in g.notes)

    only_fake = FakeLLM({GuidanceNarrative: GuidanceNarrative(summary="LLM", points=[fake])})
    g2 = RAGAgent(FakeStore(), only_fake).run("domates", "ciceklenme")
    assert g2.generated_by == "rule" and g2.points               # tamamen dayanaksız -> kural tabanlı


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def make_pipeline(store=None, llm=None, rain=0.0, moisture=24.0, logs=None, **cfg):
    sim = SoilSensorSimulator(initial_moisture=moisture, npk=(20.0, 10.0, 90.0), start=datetime(2026, 7, 15), seed=7)
    config = FieldConfig(**({"crop": "domates", "days_since_sowing": 70, "area_da": 5} | cfg))
    return AgriPipeline(config, weather=weather(base_temp=30, amp=8, humidity=35, rain_mm=rain),
                        sensor_source=SimulatedSensorSource(sim), vector_store=store, llm=llm,
                        log_store=logs or LogStore(":memory:"))


def test_pipeline_end_to_end_order_and_report(tmp_path):
    logs = LogStore(":memory:")
    pipe = make_pipeline(store=FakeStore(), logs=logs)
    pipe.reports_dir = tmp_path
    r = pipe.run(report_date=date(2026, 7, 15), apply_actions=True)

    assert isinstance(r, DailyReport)
    assert [s.name for s in r.steps] == STEP_ORDER
    assert all(s.status in ("ok", "fallback") for s in r.steps)
    assert r.stage == "ciceklenme" and r.climate and r.sensor and r.guidance
    assert r.irrigation["irrigate"] and r.irrigation["gross_mm"] > 0
    kinds = [a.kind for a in r.actions]
    assert "sulama" in kinds and "gubreleme" in kinds and "uyari" in kinds   # sıcak hava uyarısı
    irr = next(a for a in r.actions if a.kind == "sulama")
    assert irr.amount == r.irrigation["gross_mm"] and irr.citations

    md = r.to_markdown()
    for heading in ("Yapılacaklar", "İklim Değerlendirmesi", "Toprak Sensörü", "Kaynaklı Zirai Öneriler", "İş Akışı"):
        assert heading in md
    assert (tmp_path / "rapor_domates_2026-07-15.md").exists()
    assert DailyReport.model_validate_json((tmp_path / "rapor_domates_2026-07-15.json").read_text(encoding="utf-8"))

    actions = [d["action"] for d in logs.recent_decisions()]
    assert "sulama" in actions and "gubreleme" in actions
    assert len(logs.recent_sensor(100)) == 24
    assert pipe.sensor_source.sim.total_irrigation_mm == pytest.approx(r.irrigation["net_mm"])   # kapalı döngü


def test_pipeline_heavy_rain_postpones_fertilization():
    logs = LogStore(":memory:")
    pipe = make_pipeline(rain=3.0, logs=logs)
    n_before = pipe.sensor_source.sim.n
    r = pipe.run(date(2026, 7, 15), apply_actions=True)
    fert = next(a for a in r.actions if a.kind == "gubreleme")
    assert "ERTELENDİ" in fert.title
    assert "gubreleme_ertelendi" in [d["action"] for d in logs.recent_decisions()]
    assert pipe.sensor_source.sim.n <= n_before                    # ertelenen gübre uygulanmadı


def test_pipeline_degrades_gracefully():
    # vektör deposu yok -> vektör tarama atlanır, akış tamamlanır
    r = make_pipeline(store=None).run(date(2026, 7, 15))
    assert r.step("vektor_tarama").status == "skipped" and r.irrigation is not None

    # sensör verisi yok -> doz hesaplama atlanır, rapor yine üretilir
    pipe = make_pipeline()
    pipe.sensor_source = StaticSensorSource([])
    r2 = pipe.run(date(2026, 7, 15))
    assert r2.step("veri_getirme").status == "fallback" and r2.step("doz_hesaplama").status == "skipped"
    assert r2.irrigation is None and r2.step("gunluk_rapor").status == "ok"
    assert any("Sensör" in w for w in r2.warnings)

    # bozuk ajan -> adım 'error', akış devam eder
    pipe3 = make_pipeline()
    pipe3.rag_agent.run = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("çöktü"))
    pipe3.vector_store = FakeStore()
    r3 = pipe3.run(date(2026, 7, 15))
    assert r3.step("vektor_tarama").status == "error" and r3.step("doz_hesaplama").status == "ok"


def test_pipeline_with_fake_llm_and_fallback():
    llm = FakeLLM({
        ClimateNarrative: ClimateNarrative(summary="İklim LLM", irrigation_timing="Sabah"),
        SensorNarrative: SensorNarrative(summary="Sensör LLM"),
        GuidanceNarrative: GuidanceNarrative(summary="RAG LLM", points=[
            GuidancePoint(topic="sulama", text="Kaynaklı öneri.", citations=[1])]),
    })
    rule = make_pipeline(store=FakeStore()).run(date(2026, 7, 15))
    r = make_pipeline(store=FakeStore(), llm=llm).run(date(2026, 7, 15))
    assert r.llm_used and r.climate.summary == "İklim LLM" and r.guidance.generated_by == "llm"
    assert r.irrigation == rule.irrigation                         # doz LLM'den etkilenmez

    broken = FakeLLM({k: TimeoutError("zaman aşımı") for k in (ClimateNarrative, SensorNarrative, GuidanceNarrative)})
    r2 = make_pipeline(store=FakeStore(), llm=broken).run(date(2026, 7, 15))
    assert not r2.llm_used and r2.step("veri_getirme").status == "fallback"
    assert r2.irrigation == rule.irrigation


def test_field_config_validation():
    assert FieldConfig(crop="wheat", days_since_sowing=150).stage_obj.key == "ciceklenme"
    with pytest.raises(ValueError):
        FieldConfig(crop="domates")
    with pytest.raises(KeyError):
        FieldConfig(crop="mısır", stage="ekim")


def test_pipeline_with_real_vector_store(tmp_path):
    pytest.importorskip("langchain_chroma")
    from rag.vector_store import AgriVectorStore, HashEmbeddings
    vs = AgriVectorStore(persist_directory=tmp_path / "db", embeddings=HashEmbeddings(), data_dir=ROOT / "data")
    vs.index()
    r = make_pipeline(store=vs).run(date(2026, 7, 15))
    assert r.step("vektor_tarama").status == "ok"
    assert r.guidance.sources and r.guidance.points
    assert all(set(p.citations) <= set(range(1, len(r.guidance.sources) + 1)) for p in r.guidance.points)
