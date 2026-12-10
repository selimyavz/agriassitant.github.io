"""Birim testleri: Bug 1–6 ve Bug 8 düzeltmeleri için regresyon doğrulaması."""
from __future__ import annotations

import importlib
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.schemas import ClimateNarrative, GuidanceNarrative, GuidancePoint, SensorNarrative
from app.controller import DashboardController
from data.logger import LogStore
from tools import calculator as calc
from tools.iot_mock import MM_TO_PCT, SensorConfig, SoilSensorSimulator
from tools.weather import MockWeatherProvider, WeatherService
from workflow.benchmark import _commercial_kg_from_npk, run_benchmark
from workflow.cooldown import CooldownConfig, CooldownManager, SensorSnapshot
from workflow.hitl import ApprovalProposal, HITLManager, UserDecision
from workflow.pipeline import AgriPipeline, FieldConfig, SimulatedSensorSource, StaticSensorSource
from workflow.report import StepRecord

T0 = datetime(2026, 7, 15, 8, 0)


class _FakeLLM:
    def __init__(self, outputs: dict):
        self.outputs = outputs

    def with_structured_output(self, schema):
        def run(_prompt_value):
            return self.outputs[schema]
        return run


def _weather() -> WeatherService:
    return WeatherService(providers=[MockWeatherProvider(base_temp=30.0, amp=8.0, humidity=35.0, rain_mm=0.0)])


def _static_readings(
    ts: datetime = T0,
    moisture: float = 24.0,
    npk: tuple[float, float, float] = (20.0, 10.0, 90.0),
) -> list[dict]:
    offsets = [-0.15, -0.05, 0.10, -0.10, 0.15, 0.0]
    return [
        {
            "timestamp": ts - timedelta(hours=5 - i),
            "moisture": round(moisture + offsets[i], 2),
            "n": npk[0],
            "p": npk[1],
            "k": npk[2],
            "ec": 1.2,
            "ph": 6.5,
            "temp": 26.0,
        }
        for i in range(6)
    ]


# ----------------------------------------------------------------------------
# Bug 1: Planner vs. Simulator Soil Physics Alignment
# ----------------------------------------------------------------------------
def test_bug1_sensor_root_depth_physics_and_validation():
    assert MM_TO_PCT == 0.5
    assert SensorConfig().root_depth_m == 0.20

    with pytest.raises(ValueError):
        SensorConfig(root_depth_m=0.0)
    with pytest.raises(ValueError):
        SensorConfig(root_depth_m=-0.5)
    with pytest.raises(TypeError):
        SensorConfig(root_depth_m=True)  # type: ignore[arg-type]

    # 0.70 m kök derinliğinde 70 mm sızma -> 70 / (10 * 0.70) = +%10.0 hacimsel nem
    cfg = SensorConfig(
        root_depth_m=0.70,
        base_loss_per_hour=0.0,
        moisture_noise=0.0,
        infiltration_tau_h=0.001,
    )
    sim = SoilSensorSimulator(initial_moisture=20.0, config=cfg, seed=1)
    sim.irrigate(70.0)
    sim.step(60.0)
    assert sim.moisture == pytest.approx(30.0, abs=0.05)


def test_bug1_controller_and_pipeline_sync_stage_root_depth():
    ctrl = DashboardController(db_path=":memory:", vector_store=None, llm=None, start_time=T0)
    try:
        # Varsayılan: domates, 70. gün (ciceklenme -> 0.70 m)
        assert ctrl.sim.cfg.root_depth_m == pytest.approx(0.70)

        # Yalnızca evre değiştiğinde (ekim -> 0.25 m) sıfırlamadan kök derinliği güncellenir
        ctrl.configure(crop="domates", stage="ekim", area_da=5.0)
        assert ctrl.sim.cfg.root_depth_m == pytest.approx(0.25)

        # Ürün değiştiğinde (bugday / ciceklenme -> 1.20 m)
        ctrl.configure(crop="bugday", stage="ciceklenme", area_da=10.0)
        assert ctrl.sim.cfg.root_depth_m == pytest.approx(1.20)
    finally:
        ctrl.close()

    # AgriPipeline da simülatör kök derinliğini senkronize eder
    sim = SoilSensorSimulator(initial_moisture=24.0, start=T0 - timedelta(hours=6), seed=7)
    pipe = AgriPipeline(
        FieldConfig(crop="bugday", stage="gelisim", area_da=5.0),
        weather=_weather(),
        sensor_source=SimulatedSensorSource(sim, hours=6.0, step_minutes=60.0),
        vector_store=None,
        llm=None,
    )
    assert sim.cfg.root_depth_m == pytest.approx(calc.root_depth("bugday", "gelisim"))
    pipe.config = FieldConfig(crop="bugday", stage="ciceklenme", area_da=5.0)
    pipe.run(reference_time=T0)
    assert sim.cfg.root_depth_m == pytest.approx(1.20)


def test_bug1_benchmark_preserves_stage_root_depth_and_rain_balance():
    from workflow.benchmark import WeatherScenarioDay

    # Sürekli yağışta (24 mm/gün = 19.2 mm/gün efektif) 0.70 m kök bölgesinde nem korunur ve akıllı ajan su tasarrufu sağlar
    rainy = [
        WeatherScenarioDay("Yağışlı", base_temp=18.0, amp=3.5, humidity=88.0, wind_ms=3.5, rain_3h_mm=3.0)
        for _ in range(10)
    ]
    res = run_benchmark(
        crop="domates",
        stage="ciceklenme",
        days=10,
        area_da=5.0,
        weather_sequence=rainy,
        initial_moisture=34.0,
        seed=11,
    )
    assert res.summary.water_saved_pct > 50.0
    assert res.smart.irrigation_count == 0


# ----------------------------------------------------------------------------
# Bug 2: pH Warning vs. Fertilizer Choice Alignment
# ----------------------------------------------------------------------------
def test_bug2_ph_warning_and_nitrogen_source_alignment():
    assert calc.nitrogen_source_for_ph("domates", 6.8) == "Üre (46-0-0)"
    assert calc.nitrogen_source_for_ph("domates", 7.1) == "Amonyum Sülfat (21-0-0)"
    assert calc.nitrogen_source_for_ph("bugday", 7.1) == "Üre (46-0-0)"
    assert calc.nitrogen_source_for_ph("bugday", 7.6) == "Amonyum Sülfat (21-0-0)"

    # Domates çiçeklenmede pH=7.1 (> 6.8) iken hem Amonyum Sülfat seçilmeli hem de uyarı tutarlı olmalı
    plan = calc.fertilizer_plan("domates", "ciceklenme", 10.0, 10.0, 100.0, ec_ds_m=1.0, ph=7.1)
    assert "Amonyum Sülfat (21-0-0)" in plan.products_kg_da
    assert "Üre (46-0-0)" not in plan.products_kg_da
    assert any("asidik karakterli azot kaynağı seçildi" in w for w in plan.warnings)

    # Azot uygulanmadığında (ör. hasat evresi: base_n=0) uyarı yanlışlıkla asidik N kaynağı seçildi dememeli
    no_n_plan = calc.fertilizer_plan("domates", "hasat", 10.0, 10.0, 100.0, ec_ds_m=1.0, ph=7.1)
    assert "Amonyum Sülfat (21-0-0)" not in no_n_plan.products_kg_da
    assert not any("asidik karakterli azot kaynağı seçildi" in w for w in no_n_plan.warnings)
    assert any("mikro element eksikliği" in w for w in no_n_plan.warnings)

    # HITL compute_final_dose da aynı pH kuralını kullanır
    prop = ApprovalProposal(
        created_ts=T0,
        crop="domates",
        stage="ciceklenme",
        action_type="gubreleme",
        proposed_amount=10.0,
        unit="kg/da",
        proposed_details={"area_da": 2.0, "splits": 1},
        sensor_snapshot=SensorSnapshot(moisture_pct=25.0, n_ppm=20.0, p_ppm=10.0, k_ppm=100.0, ec_ds_m=1.0, ph=7.1),
    )
    from workflow.hitl import compute_final_dose

    amt, details = compute_final_dose(
        prop,
        UserDecision(status="modified", modified_nutrients_kg_da={"N": 4.2, "P2O5": 0.0, "K2O": 0.0}, reason="pH uyumlu"),
    )
    assert "Amonyum Sülfat (21-0-0)" in details["products_kg_da"]
    assert amt == pytest.approx(20.0, abs=0.05)

    # Benchmark ticari gübre hesabı da crop verildiğinde pH sınırına uyar
    assert _commercial_kg_from_npk((4.2, 0.0, 0.0), ph=7.1, crop="domates") == pytest.approx(20.0, abs=0.05)
    assert _commercial_kg_from_npk((4.6, 0.0, 0.0), ph=7.1, crop="bugday") == pytest.approx(10.0, abs=0.05)


# ----------------------------------------------------------------------------
# Bug 3: Clock Synchronization (Zero Drift)
# ----------------------------------------------------------------------------
def test_bug3_controller_and_simulator_clock_stay_synchronized():
    ctrl = DashboardController(db_path=":memory:", vector_store=None, llm=None, start_time=T0)
    try:
        for i in range(3):
            rep = ctrl.run_analysis(weather_mode="simulation", weather_scenario="ilik_acik")
            assert ctrl.sim.now == ctrl.current_time
            assert rep.sensor is not None and rep.sensor.reading_count >= 6
            assert rep.sensor.latest_timestamp == ctrl.current_time

        assert ctrl.current_time == T0 + timedelta(hours=2)

        ctrl.advance_time(6.0, simulate_soil=True)
        assert ctrl.sim.now == ctrl.current_time == T0 + timedelta(hours=8)

        rep_after_adv = ctrl.run_analysis(weather_mode="simulation", weather_scenario="ilik_acik")
        assert ctrl.sim.now == ctrl.current_time == T0 + timedelta(hours=8)
        assert rep_after_adv.sensor is not None and rep_after_adv.sensor.latest_timestamp == ctrl.current_time

        # Kısa zaman ilerletme (< 1 saat) ve reset_simulator() sonrası da sapma olmaz
        ctrl.advance_time(0.5, simulate_soil=True)
        assert ctrl.sim.now == ctrl.current_time == T0 + timedelta(hours=8, minutes=30)

        ctrl.reset_simulator()
        ctrl.run_analysis(weather_mode="simulation", weather_scenario="ilik_acik")
        assert ctrl.sim.now == ctrl.current_time == T0 + timedelta(hours=8, minutes=30)
    finally:
        ctrl.close()


# ----------------------------------------------------------------------------
# Bug 4: Cross-Session SQLite Cooldown & Duplicate Pending Approvals
# ----------------------------------------------------------------------------
def test_bug4_cross_session_cooldown_no_negative_lockout_and_time_resume(tmp_path):
    db_file = tmp_path / "logs.db"

    # Oturum 1: T0 + 24 saatte uygulama kaydeder
    store1 = LogStore(db_file)
    mgr1 = CooldownManager(CooldownConfig(irrigation_cooldown_hours=12.0), log_store=store1)
    snap = SensorSnapshot(moisture_pct=25.0, n_ppm=20.0, p_ppm=10.0, k_ppm=90.0)
    mgr1.record_applied("domates", "sulama", 20.0, "mm (brüt)", snap, ts=T0 + timedelta(hours=24))
    store1.close()

    # Oturum 2: Geçmiş bir zaman damgasıyla (T0) değerlendirse bile kilitlenmez
    store2 = LogStore(db_file)
    mgr2 = CooldownManager(CooldownConfig(irrigation_cooldown_hours=12.0), log_store=store2)
    ev = mgr2.evaluate("domates", "sulama", snap, now=T0)
    assert ev.suppressed is False
    assert ev.status == "expired"
    assert ev.elapsed_hours is None
    assert ev.remaining_hours == 0.0
    store2.close()

    # DashboardController start_time=None ile yeniden açıldığında veritabanındaki son zamanı sürdürür
    ctrl2 = DashboardController(db_path=db_file, vector_store=None, llm=None)
    try:
        assert ctrl2.current_time == T0 + timedelta(hours=24)
    finally:
        ctrl2.close()


def _load_streamlit_app(monkeypatch):
    if "streamlit" not in sys.modules:
        try:
            importlib.import_module("streamlit")
        except ImportError:
            stub = ModuleType("streamlit")
            stub.session_state = {}  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "streamlit", stub)
    sys.modules.pop("app.streamlit_app", None)
    return importlib.import_module("app.streamlit_app")


def test_bug4_hitl_submit_deduplicates_pending_and_streamlit_startup_guard(tmp_path, monkeypatch):
    db_file = tmp_path / "logs.db"
    store = LogStore(db_file)
    hitl = HITLManager(log_store=store, handler=None)
    snap = SensorSnapshot(moisture_pct=24.0, n_ppm=20.0, p_ppm=10.0, k_ppm=90.0)
    prop = ApprovalProposal(
        created_ts=T0,
        crop="domates",
        stage="ciceklenme",
        action_type="sulama",
        proposed_amount=22.0,
        unit="mm (brüt)",
        sensor_snapshot=snap,
    )
    first = hitl.submit(prop)
    second = hitl.submit(prop.model_copy(update={"created_ts": T0 + timedelta(hours=1)}))
    assert first.approval_id == second.approval_id
    assert len(store.recent_approvals(crop="domates", status="pending")) == 1
    store.close()

    # Streamlit _get_controller() var olan veritabanında reload sırasında yeni pending satırı şişirmez
    streamlit_app = _load_streamlit_app(monkeypatch)

    fake_st = SimpleNamespace(session_state={})
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    monkeypatch.setattr(
        streamlit_app,
        "DashboardController",
        lambda reports_dir=None, llm=None: DashboardController(
            db_path=db_file, vector_store=None, llm=None, reports_dir=tmp_path / "reports"
        ),
    )

    ctrl = streamlit_app._get_controller()
    try:
        # Mevcut history olduğu için başlangıçta otomatik run_analysis çalıştırılmamalı
        assert ctrl.last_report is None
        assert len(ctrl.log_store.recent_approvals(status="pending")) == 1
    finally:
        ctrl.close()

    # Taze veritabanında ilk açılış otomatik analizi üretir; ikinci reload tekrar üretmez
    fresh_db = tmp_path / "fresh.db"
    monkeypatch.setattr(streamlit_app, "st", SimpleNamespace(session_state={}))
    monkeypatch.setattr(
        streamlit_app,
        "DashboardController",
        lambda reports_dir=None, llm=None: DashboardController(
            db_path=fresh_db, vector_store=None, llm=None, reports_dir=tmp_path / "reports2"
        ),
    )
    ctrl_fresh = streamlit_app._get_controller()
    try:
        assert ctrl_fresh.last_report is not None
        assert ctrl_fresh.last_benchmark is not None
        first_pending_count = len(ctrl_fresh.log_store.recent_approvals(status="pending"))
        assert first_pending_count >= 1
    finally:
        ctrl_fresh.close()

    monkeypatch.setattr(streamlit_app, "st", SimpleNamespace(session_state={}))
    ctrl_reload = streamlit_app._get_controller()
    try:
        assert ctrl_reload.last_report is None
        assert len(ctrl_reload.log_store.recent_approvals(status="pending")) == first_pending_count
    finally:
        ctrl_reload.close()


# ----------------------------------------------------------------------------
# Bug 5: Cooldown Recording Parity (apply_actions=False)
# ----------------------------------------------------------------------------
def test_bug5_apply_actions_false_records_cooldown_in_auto_and_hitl():
    cd_cfg = CooldownConfig(irrigation_cooldown_hours=12.0, fertilization_cooldown_hours=72.0)
    cfg = FieldConfig(crop="domates", stage="ciceklenme", area_da=2.0)

    # Auto mod (require_approval=False, apply_actions=False)
    logs_auto = LogStore(":memory:")
    sim_auto = SoilSensorSimulator(initial_moisture=25.0, npk=(25.0, 15.0, 120.0), start=T0 - timedelta(hours=6), seed=7)
    n_start = sim_auto.n
    pipe_auto = AgriPipeline(
        cfg,
        weather=_weather(),
        sensor_source=StaticSensorSource(_static_readings(T0, moisture=25.0, npk=(25.0, 15.0, 120.0))),
        vector_store=None,
        llm=None,
        log_store=logs_auto,
        require_approval=False,
        cooldown_config=cd_cfg,
    )
    r1 = pipe_auto.run(reference_time=T0, apply_actions=False)
    assert r1.irrigation["irrigate"] is True
    assert sim_auto.total_irrigation_mm == 0.0 and sim_auto.n == n_start
    assert pipe_auto.cooldown.get_last_state("domates", "sulama") is not None
    assert pipe_auto.cooldown.get_last_state("domates", "gubreleme") is not None

    t1 = T0 + timedelta(hours=2)
    pipe_auto.sensor_source = StaticSensorSource(_static_readings(t1, moisture=24.5, npk=(24.8, 14.9, 119.5)))
    r2 = pipe_auto.run(reference_time=t1, apply_actions=False)
    assert r2.cooldown_for("sulama").suppressed is True
    assert r2.cooldown_for("gubreleme").suppressed is True

    # HITL mod (require_approval=True, apply_actions=False) eşdeğer cooldown davranışı
    logs_hitl = LogStore(":memory:")
    pipe_hitl = AgriPipeline(
        cfg,
        weather=_weather(),
        sensor_source=StaticSensorSource(_static_readings(T0, moisture=25.0, npk=(25.0, 15.0, 120.0))),
        vector_store=None,
        llm=None,
        log_store=logs_hitl,
        require_approval=True,
        approval_handler=lambda _: UserDecision(status="approved", reason="Onay"),
        cooldown_config=cd_cfg,
    )
    pipe_hitl.run(reference_time=T0, apply_actions=False)
    pipe_hitl.sensor_source = StaticSensorSource(_static_readings(t1, moisture=24.5, npk=(24.8, 14.9, 119.5)))
    r2_hitl = pipe_hitl.run(reference_time=t1, apply_actions=False)
    assert r2_hitl.cooldown_for("sulama").suppressed is True
    assert r2_hitl.cooldown_for("gubreleme").suppressed is True


# ----------------------------------------------------------------------------
# Bug 6: LLM Toggle & Status in Pipeline and Controller
# ----------------------------------------------------------------------------
def test_bug6_llm_toggle_and_status(monkeypatch):
    fake_llm = _FakeLLM({
        ClimateNarrative: ClimateNarrative(summary="LLM İklim", irrigation_timing="Sabah"),
        SensorNarrative: SensorNarrative(summary="LLM Sensör"),
        GuidanceNarrative: GuidanceNarrative(summary="LLM RAG", points=[
            GuidancePoint(topic="sulama", text="Öneri", citations=[1]),
        ]),
    })
    ctrl = DashboardController(db_path=":memory:", vector_store=None, llm=fake_llm, start_time=T0)
    try:
        assert ctrl.llm_enabled is True
        assert ctrl.llm_status()["enabled"] is True

        rep_on = ctrl.run_analysis(weather_mode="simulation", weather_scenario="ilik_acik")
        assert rep_on.llm_used is True
        assert ctrl.llm_status()["last_report_used"] is True

        assert ctrl.set_llm_enabled(False) is False
        assert ctrl.llm_enabled is False
        assert ctrl.pipeline.climate_agent.llm is None
        assert ctrl.pipeline.sensor_agent.llm is None
        assert ctrl.pipeline.rag_agent.llm is None
        rep_off = ctrl.run_analysis(weather_mode="simulation", weather_scenario="ilik_acik")
        assert rep_off.llm_used is False

        assert ctrl.set_llm_enabled(True) is True
        assert ctrl.pipeline.climate_agent.llm is fake_llm
    finally:
        ctrl.close()

    # API anahtarı yokken güvenli fallback
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ctrl_no_key = DashboardController(db_path=":memory:", vector_store=None, llm=None, start_time=T0)
    try:
        assert ctrl_no_key.llm_enabled is False
        assert ctrl_no_key.set_llm_enabled(True) is False
        assert ctrl_no_key.llm_status()["has_api_key"] is False
    finally:
        ctrl_no_key.close()


# ----------------------------------------------------------------------------
# Bug 8: HTML Escaping in Streamlit Step Cards
# ----------------------------------------------------------------------------
def test_bug8_step_card_html_escapes_untrusted_content(monkeypatch):
    streamlit_app = _load_streamlit_app(monkeypatch)

    rec = StepRecord(
        name="veri_getirme",
        status="error",
        duration_ms=14.2,
        detail='<script>alert("xss")</script> & <img src=x onerror=alert(1)>',
    )
    rendered = streamlit_app.render_step_card_html(rec)
    assert "<script" not in rendered
    assert "<img" not in rendered
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in rendered
    assert "&amp; &lt;img src=x onerror=alert(1)&gt;" in rendered
