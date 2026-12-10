"""FAZ 5 birim testleri: Sabit Takvim vs Akıllı Ajan Simülasyonu ve Arayüz Denetleyicisi (`app/`).

Çalıştırma: proje kökünden `python -m pytest tests -q`
"""
import ast
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.controller import DashboardController, build_weather_service
from workflow.benchmark import (
    FixedScheduleConfig,
    WeatherScenarioDay,
    build_weather_sequence,
    run_benchmark,
)
from workflow.cooldown import CooldownConfig


# ----------------------------------------------------------------------------
# 1. Sabit Takvim vs Akıllı Ajan Karşılaştırma Simülasyonu
# ----------------------------------------------------------------------------
def test_benchmark_rainy_scenario_saves_water_and_fertilizer():
    # Sürekli yağışlı senaryoda sabit takvim körü körüne sulama/gübreleme yaparken,
    # akıllı ajan yağışı hesaba katıp sulamayı atlar ve yoğun yağışta gübreyi erteler.
    rainy_days = [
        WeatherScenarioDay("Kuvvetli yağış", base_temp=18.0, amp=3.5, humidity=88.0, wind_ms=3.5, rain_3h_mm=3.0)
        for _ in range(12)
    ]
    sched = FixedScheduleConfig(
        irrigation_interval_days=2,
        irrigation_gross_mm=30.0,
        fertilization_interval_days=4,
        fertilizer_npk_kg_da=(3.0, 2.0, 4.0),
    )
    res = run_benchmark(
        crop="domates",
        stage="ciceklenme",
        days=12,
        area_da=5.0,
        weather_sequence=rainy_days,
        fixed_schedule=sched,
        initial_moisture=34.0,
        seed=11,
    )

    assert res.fixed_calendar.irrigation_count == 6
    assert res.smart.total_water_gross_mm < res.fixed_calendar.total_water_gross_mm
    assert res.summary.water_saved_mm > 0 and res.summary.water_saved_m3 > 0
    assert res.summary.water_saved_pct > 50.0

    # Yoğun yağışta (24 mm/gün >= 15 mm) ajan gübreyi erteler, sabit takvim 3 kez uygular
    assert res.smart.fertilization_count == 0
    assert res.fixed_calendar.fertilization_count == 3
    assert res.summary.fertilizer_saved_kg_da > 0
    assert res.smart.drained_water_pct <= res.fixed_calendar.drained_water_pct
    assert res.summary.differing_decision_days > 0


def test_benchmark_deterministic_and_outputs_for_both_crops():
    r1 = run_benchmark(crop="domates", stage="ciceklenme", days=14, area_da=4.0, climate_profile="degisken", seed=21)
    r2 = run_benchmark(crop="domates", stage="ciceklenme", days=14, area_da=4.0, climate_profile="degisken", seed=21)

    # Aynı tohum ile tamamen deterministik sonuç
    assert r1.smart == r2.smart
    assert r1.fixed_calendar == r2.fixed_calendar
    assert r1.summary == r2.summary
    assert len(r1.daily) == 14
    assert r1.smart.total_water_m3 == pytest.approx(r1.smart.total_water_gross_mm * 4.0, abs=0.05)

    # Tablo, grafik serisi, SVG ve Markdown çıktıları eksiksiz üretilir
    summary_rows = r1.to_summary_rows()
    daily_rows = r1.to_daily_rows()
    series = r1.to_chart_series()
    svg = r1.to_svg_moisture_chart()
    md = r1.to_markdown()

    assert len(summary_rows) >= 10
    assert len(daily_rows) == 14
    assert set(series.keys()) == {"moisture", "cumulative_water", "cumulative_fertilizer", "daily_water"}
    assert len(series["moisture"]) == 14
    assert svg.startswith("<svg") and "<polyline" in svg
    assert "Özet Kıyaslama Tablosu" in md and "Günlük Toprak Nemi" in md

    # Buğday kurak senaryo testi
    wheat = run_benchmark(crop="bugday", stage="ciceklenme", days=10, area_da=20.0, climate_profile="kurak", seed=5)
    assert wheat.crop == "bugday" and len(wheat.daily) == 10
    assert wheat.smart.irrigation_count >= 1


def test_benchmark_validation_errors():
    with pytest.raises(ValueError):
        run_benchmark(days=0)
    with pytest.raises(ValueError):
        run_benchmark(area_da=-2.0)
    with pytest.raises(ValueError):
        FixedScheduleConfig(irrigation_interval_days=0)
    with pytest.raises(KeyError):
        build_weather_sequence(5, profile="bilinmeyen")


# ----------------------------------------------------------------------------
# 2. Arayüz Denetleyicisi (`DashboardController`) - HITL, Cooldown ve SQLite
# ----------------------------------------------------------------------------
def test_dashboard_controller_hitl_and_cooldown_lifecycle():
    ctrl = DashboardController(
        db_path=":memory:",
        vector_store=None,
        llm=None,
        start_time=datetime(2026, 7, 15, 8, 0),
    )
    try:
        # Gün üzerinden evre belirleme (70. gün domates -> çiçeklenme)
        cfg = ctrl.configure(
            crop="domates",
            days_since_sowing=70,
            area_da=3.0,
            require_approval=True,
            cooldown_config=CooldownConfig(
                irrigation_cooldown_hours=12.0,
                fertilization_cooldown_hours=72.0,
                moisture_drop_threshold_pct=4.0,
            ),
        )
        assert cfg.stage_obj.key == "ciceklenme"

        # Sensörü evre alt sınırının (%30) altına ama kritik sınırın (%22) üstüne çekip analizi çalıştır
        ctrl.override_sensor(moisture_pct=26.5, n_ppm=20.0, p_ppm=12.0, k_ppm=100.0)
        rep = ctrl.run_analysis(weather_mode="simulation", weather_scenario="sicak_dalga")
        pending = ctrl.pending_approvals()
        assert len(pending) == 2
        assert ctrl.current_sensor_state()["total_irrigation_mm"] == 0.0

        # 1) Sulama önerisini DOZ DÜZENLEYEREK (20 mm brüt -> 18 mm net) onayla
        irr_prop = next(p for p in pending if p.action_type == "sulama")
        resolved_irr = ctrl.resolve_hitl(
            approval_id=irr_prop.approval_id,
            status="modified",
            modified_amount=20.0,
            reason="Arayüzden 20 mm olarak düzenlendi",
            apply_actions=True,
        )
        assert resolved_irr.status == "modified"
        assert resolved_irr.final_amount == pytest.approx(20.0)
        assert ctrl.current_sensor_state()["total_irrigation_mm"] == pytest.approx(18.0)

        # Son rapordaki aksiyon da senkronize güncellenmiş olmalı
        irr_act = next(a for a in ctrl.last_report.actions if a.approval_id == irr_prop.approval_id)
        assert irr_act.approval_status == "modified" and irr_act.amount == pytest.approx(20.0)

        # 2) Gübreleme önerisini REDDET
        fert_prop = next(p for p in pending if p.action_type == "gubreleme")
        resolved_fert = ctrl.resolve_hitl(
            approval_id=fert_prop.approval_id,
            status="rejected",
            reason="Yaprak gübresi tercih edilecek",
            apply_actions=True,
        )
        assert resolved_fert.status == "rejected"
        assert ctrl.pending_approvals() == []

        # SQLite geçmiş tabloları kontrolü
        hist = ctrl.approval_history()
        assert {h["status"] for h in hist} == {"modified", "rejected"}
        assert len(ctrl.decision_history()) >= 2

        # Cooldown durumu: sulama onaylandığı için aktif, gübreleme reddedildiği için kayıt yok
        cards = {c["action_type"]: c for c in ctrl.cooldown_overview()}
        assert cards["sulama"]["memory"] is not None
        assert cards["gubreleme"]["memory"] is None

        # Nemi benzer seviyede (%26.5 -> ~%25.3, kritik %22 üstünde) tutarak tekrar analiz çalıştır -> sulama cooldown ile bastırılır
        ctrl.override_sensor(moisture_pct=26.5)
        rep2 = ctrl.run_analysis(weather_mode="simulation", weather_scenario="ilik_acik")
        cd_irr = rep2.cooldown_for("sulama")
        assert cd_irr is not None and cd_irr.suppressed is True

        # Cooldown hafızasını temizleyince hafıza sıfırlanır
        ctrl.clear_cooldown_memory("sulama")
        cards_after = {c["action_type"]: c for c in ctrl.cooldown_overview()}
        assert cards_after["sulama"]["memory"] is None
    finally:
        ctrl.close()


def test_dashboard_controller_crop_switch_live_weather_and_comparison():
    ctrl = DashboardController(db_path=":memory:", vector_store=None, llm=None)
    try:
        # Buğday + manuel evre seçimi + canlı veri modu (API anahtarı yoksa güvenli mock fallback)
        ctrl.configure(crop="bugday", stage="gelisim", area_da=10.0, require_approval=False)
        assert ctrl.config.crop == "bugday" and ctrl.config.stage_obj.key == "gelisim"

        live_svc = build_weather_service(mode="live")
        cur = live_svc.get_current()
        assert cur.temp_c is not None

        custom_rep = ctrl.run_analysis(
            weather_mode="simulation",
            weather_scenario="ozel",
            custom_weather={"base_temp": 29.0, "amp": 7.0, "humidity": 40.0, "wind": 3.0, "rain_mm": 0.0},
        )
        assert custom_rep.crop == "bugday"

        # Vektör deposu kapalıyken güvenli RAG yanıtı
        rag_out = ctrl.ask_knowledge_base("Buğday kardeşlenmede azot")
        assert "answer" in rag_out and isinstance(rag_out["citations"], list)

        # Karşılaştırma simülasyonu çağrısı
        bench = ctrl.run_schedule_comparison(days=8, climate_profile="degisken")
        assert bench.crop == "bugday" and len(bench.daily) == 8
    finally:
        ctrl.close()


def test_streamlit_app_syntax_is_valid():
    # streamlit kurulu olmasa bile app/streamlit_app.py dosyasının sözdizimi (AST) doğrulanır
    app_file = ROOT / "app" / "streamlit_app.py"
    source = app_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_file))
    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "main" in func_names
