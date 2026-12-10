"""FAZ 1 birim testleri. Çalıştırma: proje kökünden `python -m pytest tests -q`."""
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.crops import get_crop, list_crops, STAGE_ORDER
from data.documents import load_directory
from data.logger import LogStore
from tools.iot_mock import SoilSensorSimulator
from tools.weather import (MGMProvider, MockWeatherProvider, OpenWeatherProvider,
                           WeatherService, WeatherError)


def test_crops_have_four_stages():
    assert set(list_crops()) == {"domates", "bugday"}
    for k in list_crops():
        c = get_crop(k)
        assert [s.key for s in c.stages] == STAGE_ORDER
        assert c.stage_for_day(0).key == "ekim"
        assert c.stage_for_day(10_000).key == "hasat"
    with pytest.raises(KeyError):
        get_crop("mısır")
    assert get_crop("Tomato").key == "domates"


def test_documents_load():
    docs = load_directory(crop="domates")
    assert docs and all(d.metadata["crop"] in ("domates", "genel") for d in docs)
    assert any("Çiçeklenme" in d.metadata["section"] for d in docs)


def test_log_store():
    db = LogStore(":memory:")
    db.log_sensor({"moisture": 30.0, "n": 1, "p": 2, "k": 3, "ec": 1.0, "ph": 6.5, "temp": 20}, crop="domates")
    db.log_decision("sulama", crop="domates", stage="ciceklenme", amount=12, unit="mm", reasoning="nem düşük")
    assert db.recent_sensor()[0]["moisture"] == 30.0
    assert db.recent_decisions()[0]["action"] == "sulama"


def test_moisture_daily_cycle_and_noise():
    sim = SoilSensorSimulator(initial_moisture=30, seed=42)
    rows = list(sim.run(24, 60))
    assert len(rows) == 24
    # net düşüş (sulama yok) ve gündüz kaybı > gece kaybı
    true_start = 30
    assert sim.moisture < true_start
    # gündüz (12-18) kaybı gece (00-06) kaybından büyük olmalı
    sim2 = SoilSensorSimulator(initial_moisture=30, seed=1)
    a = sim2.moisture
    for _ in range(6): sim2.step(60)
    night_loss = a - sim2.moisture
    for _ in range(6): sim2.step(60)
    b = sim2.moisture
    for _ in range(6): sim2.step(60)
    day_loss = b - sim2.moisture
    assert day_loss > night_loss > 0
    assert sim2.temperature(datetime(2026, 5, 1, 15)) > sim2.temperature(datetime(2026, 5, 1, 3))
    # gürültü: aynı gerçek durumda iki okuma farklı
    # gürültü: durum değişmeden alınan okumalar birbirinden farklı olmalı.
    # İki okumayı karşılaştırmak, 2 ondalığa yuvarlama yüzünden ~%1 olasılıkla
    # tesadüfen eşit çıkabilir; bu yüzden çok sayıda okuma kullanılır.
    state = (sim.moisture, sim.n, sim.p, sim.k, sim.ec, sim.ph)
    reads = [sim.read()["moisture"] for _ in range(20)]
    assert (sim.moisture, sim.n, sim.p, sim.k, sim.ec, sim.ph) == state  # read() durumu değiştirmez
    assert len(set(reads)) > 1
    assert all(abs(r - sim.moisture) < 5 * sim.cfg.moisture_noise for r in reads)  # gürültü makul sınırda


def test_irrigation_gradual_saturation():
    sim = SoilSensorSimulator(initial_moisture=20, seed=3)
    sim.irrigate(20)  # ~ +10%
    vals = []
    for _ in range(8):
        sim.step(30)
        vals.append(sim.moisture)
    assert vals[0] < vals[-1] or vals[2] > 20
    assert sim.moisture > 20 + 3
    # ilk adımdaki artış anlık tüm artış değil (kademeli)
    sim_b = SoilSensorSimulator(initial_moisture=20, seed=3)
    sim_b.irrigate(20)
    sim_b.step(15)
    assert sim_b.moisture < 20 + 10 and sim_b.pending_mm > 0


def test_field_capacity_cap_and_fertilize():
    sim = SoilSensorSimulator(initial_moisture=35, seed=5)
    sim.irrigate(200)
    for _ in range(48):
        sim.step(30)
    assert sim.moisture <= sim.cfg.field_capacity + 1
    n0 = sim.n
    sim.fertilize(n_kg_da=5)
    assert sim.n > n0
    r = sim.read()
    assert set(["moisture", "n", "p", "k", "ec", "ph"]) <= set(r)


def test_weather_fallback_without_key():
    ow = OpenWeatherProvider(api_key="")
    assert not ow.available
    svc = WeatherService(providers=[ow, MGMProvider()])
    cur = svc.get_current()
    assert cur.source == "mock" and cur.is_fallback
    assert len(svc.get_forecast(hours=24)) == 8
    assert cur.et0_estimate() >= 0


def test_openweather_parse_and_error_fallback():
    class Resp:
        def raise_for_status(self): pass
        def json(self):
            return {"dt": 1700000000, "main": {"temp": 18.5, "humidity": 60, "temp_min": 14, "temp_max": 21},
                    "wind": {"speed": 3}, "rain": {"1h": 1.2}, "weather": [{"description": "yağmurlu"}]}

    class Sess:
        def get(self, *a, **k): return Resp()

    d = OpenWeatherProvider(api_key="x", session=Sess()).get_current(40, 29)
    assert d.source == "openweather" and d.rain_mm == 1.2 and d.temp_c == 18.5

    class Bad:
        def get(self, *a, **k): raise ConnectionError("ağ yok")

    svc = WeatherService(providers=[OpenWeatherProvider(api_key="x", session=Bad())],
                         fallback=MockWeatherProvider())
    assert svc.get_current().is_fallback and "openweather" in svc.last_error
