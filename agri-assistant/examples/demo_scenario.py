"""Uçtan uca örnek senaryo (mock veri).

Domates (çiçeklenme) tarlası 5 gün boyunca simüle edilir: her gün farklı hava senaryosu,
FAZ 1 IoT simülatöründen sensör verisi, RAG ile kaynaklı öneri, FAO-56 doz hesabı ve
günlük rapor. Önerilen sulama/gübreleme simülatöre geri uygulanır (kapalı döngü).
Ardından buğday (başaklanma) için tek günlük rapor üretilir.

Çalıştırma (proje kökünden):
    python examples/demo_scenario.py            # LLM anahtarı varsa kullanır, yoksa kural tabanlı
    python examples/demo_scenario.py --no-llm   # tamamen deterministik
    python examples/demo_scenario.py --live     # gerçek OpenWeather (anahtar yoksa mock'a düşer)
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.logger import LogStore
from tools.iot_mock import SoilSensorSimulator
from tools.weather import MockWeatherProvider, WeatherService
from workflow.pipeline import AgriPipeline, FieldConfig, SimulatedSensorSource

SCENARIOS = [
    ("Ilık ve açık", MockWeatherProvider(base_temp=24, amp=7, humidity=55, wind=2.5, rain_mm=0)),
    ("Sıcak hava dalgası", MockWeatherProvider(base_temp=30, amp=8, humidity=35, wind=3.5, rain_mm=0)),
    ("Sağanak yağış", MockWeatherProvider(base_temp=19, amp=4, humidity=85, wind=4.0, rain_mm=3.0)),
    ("Serin ve bulutlu", MockWeatherProvider(base_temp=18, amp=5, humidity=70, wind=2.0, rain_mm=0)),
    ("Sıcak ve rüzgarlı", MockWeatherProvider(base_temp=28, amp=8, humidity=40, wind=9.0, rain_mm=0)),
]


def open_store():
    try:
        from rag.vector_store import AgriVectorStore
        vs = AgriVectorStore()
        stats = vs.index()
        print(f"[RAG] {stats.chunks_total} parça indeksli (+{stats.chunks_added} yeni), seed={stats.used_seed}")
        return vs
    except Exception as e:
        print(f"[RAG] Vektör deposu kullanılamıyor ({e}); RAG adımı atlanacak.")
        return None


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description="Otonom sulama/gübreleme asistanı demo senaryosu")
    ap.add_argument("--no-llm", action="store_true", help="LLM kullanma (kural tabanlı)")
    ap.add_argument("--live", action="store_true", help="Gerçek hava durumu servisi kullan")
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "reports"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    store = open_store()
    llm = None if args.no_llm else "auto"
    logs = LogStore(ROOT / "data" / "logs.db")
    start = date.today()

    # ---- Domates: çok günlük kapalı döngü ----
    sim = SoilSensorSimulator(initial_moisture=27, npk=(25.0, 12.0, 110.0), ec=1.4, ph=6.6,
                              start=datetime.combine(start, datetime.min.time()), seed=7)
    pipe = AgriPipeline(FieldConfig(crop="domates", days_since_sowing=70, area_da=5),
                        sensor_source=SimulatedSensorSource(sim), vector_store=store, llm=llm,
                        log_store=logs, reports_dir=args.out)
    print(f"\n=== DOMATES (çiçeklenme), 5 da | LLM: {'var' if pipe.llm else 'yok (kural tabanlı)'} ===")
    report = None
    for i in range(args.days):
        name, provider = SCENARIOS[i % len(SCENARIOS)]
        if not args.live:
            pipe.weather = WeatherService(providers=[provider])
        report = pipe.run(report_date=start + timedelta(days=i), apply_actions=True)
        c, s, irr = report.climate, report.sensor, report.irrigation
        print(f"Gün {i + 1} [{name:<18}] Tmax {c.temp_max_c:>4} °C, yağış {c.rain_forecast_mm:>5} mm, "
              f"ET0 {c.et0_mm:>4} | nem %{s.moisture_pct:>5} ({s.water_status:<7}) | "
              f"sulama: {str(irr['gross_mm']) + ' mm' if irr['irrigate'] else '-':<9} | "
              f"adımlar: {' > '.join(f'{x.name}:{x.status}' for x in report.steps)}")

    print("\n--- Son günün raporu ---\n")
    print(report.to_markdown())

    # ---- Buğday: tek gün ----
    wheat_sim = SoilSensorSimulator(initial_moisture=19, npk=(18.0, 14.0, 120.0), ec=2.0, ph=7.8, seed=3)
    wheat = AgriPipeline(FieldConfig(crop="bugday", days_since_sowing=150, area_da=20),
                         weather=WeatherService(providers=[SCENARIOS[1][1]]),
                         sensor_source=SimulatedSensorSource(wheat_sim), vector_store=store, llm=pipe.llm,
                         log_store=logs, reports_dir=args.out)
    wr = wheat.run(report_date=start)
    print("=== BUĞDAY (başaklanma), 20 da ===")
    for a in wr.actions:
        amt = f" {a.amount:g} {a.unit}" if a.amount is not None else ""
        print(f"- [{a.kind}] {a.title}{amt}")
    print(f"\nRaporlar: {args.out}")
    print("Son kararlar:", [(d["action"], d["amount"]) for d in logs.recent_decisions(4)])
    logs.close()


if __name__ == "__main__":
    main()
