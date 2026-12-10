"""FAZ 5: Akıllı Ajan Sistemi vs. Klasik Sabit Takvim Karşılaştırma Simülasyonu.

Aynı tarla, aynı başlangıç toprak durumu ve aynı günlük hava durumu dizisi üzerinde iki yaklaşımı
gün gün paralel simüle eder ve karşılaştırır:
  1. Akıllı Ajan Yaklaşımı (`AgriPipeline`): İklim + Sensör + FAO-56 su/besin dengesi + Cooldown
     hafızası + yağışta erteleme kuralları ile dinamik karar verir.
  2. Sabit Takvim Yaklaşımı (`FixedScheduleConfig`): Toprak nemine, yağış tahminine veya EC sınırına
     bakmaksızın sabit gün aralıklarıyla sabit miktarda su ve gübre uygular.

Çıktılar (`BenchmarkResult`):
  * Toplam su kullanımı (net/brüt mm ve toplam m³), sulama sayısı ve tasarruf oranı (%)
  * Toplam saf NPK ve ticari gübre kullanımı (kg/da ve toplam kg), gübreleme sayısı
  * Su stresi (kritik nem altı gün, hedef aralık dışı gün, entegre nem sapması, drenaj kaybı)
  * Günlük adım/karar farkları (`DayComparison`), özet tablo, grafik serileri, SVG grafik ve Markdown raporu.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from data.crops import Crop, Stage, get_crop
from tools import calculator as calc
from tools.iot_mock import SensorConfig, SoilSensorSimulator
from tools.weather import MockWeatherProvider, WeatherService
from workflow.cooldown import CooldownConfig
from workflow.pipeline import AgriPipeline, FieldConfig, SimulatedSensorSource

ClimateProfileKey = Literal["degisken", "kurak", "yagisli"]


@dataclass(frozen=True)
class WeatherScenarioDay:
    """Tek günlük hava durumu senaryo tanımı (`rain_3h_mm`: 3 saatlik tahmin dilimi başına yağış)."""
    label: str
    base_temp: float
    amp: float = 7.0
    humidity: float = 55.0
    wind_ms: float = 2.5
    rain_3h_mm: float = 0.0

    @property
    def daily_rain_mm(self) -> float:
        return round(self.rain_3h_mm * 8.0, 2)

    def to_weather_service(self) -> WeatherService:
        return WeatherService(
            providers=[
                MockWeatherProvider(
                    base_temp=self.base_temp,
                    amp=self.amp,
                    humidity=self.humidity,
                    wind=self.wind_ms,
                    rain_mm=self.rain_3h_mm,
                )
            ]
        )


# 7 günlük tekrarlanabilir ve gerçekçi iklim şablonları
SCENARIO_PRESETS: Dict[str, Tuple[WeatherScenarioDay, ...]] = {
    "degisken": (
        WeatherScenarioDay("Ilık ve açık", base_temp=24.0, amp=7.0, humidity=55.0, wind_ms=2.5, rain_3h_mm=0.0),
        WeatherScenarioDay("Sıcak ve açık", base_temp=27.0, amp=7.5, humidity=45.0, wind_ms=3.0, rain_3h_mm=0.0),
        WeatherScenarioDay("Sıcak hava dalgası", base_temp=31.0, amp=8.0, humidity=32.0, wind_ms=3.8, rain_3h_mm=0.0),
        WeatherScenarioDay("Sağanak yağış", base_temp=19.0, amp=4.0, humidity=86.0, wind_ms=4.5, rain_3h_mm=3.0),
        WeatherScenarioDay("Yağış sonrası serin", base_temp=20.0, amp=5.0, humidity=72.0, wind_ms=2.2, rain_3h_mm=0.5),
        WeatherScenarioDay("Açık ve rüzgarlı", base_temp=26.0, amp=7.0, humidity=48.0, wind_ms=6.0, rain_3h_mm=0.0),
        WeatherScenarioDay("Sıcak hava dalgası", base_temp=30.0, amp=8.0, humidity=35.0, wind_ms=3.2, rain_3h_mm=0.0),
    ),
    "kurak": (
        WeatherScenarioDay("Sıcak ve kuru", base_temp=28.0, amp=8.0, humidity=38.0, wind_ms=3.0, rain_3h_mm=0.0),
        WeatherScenarioDay("Çok sıcak", base_temp=31.5, amp=8.5, humidity=30.0, wind_ms=3.5, rain_3h_mm=0.0),
        WeatherScenarioDay("Kavurucu sıcak", base_temp=33.0, amp=8.5, humidity=28.0, wind_ms=4.2, rain_3h_mm=0.0),
        WeatherScenarioDay("Sıcak ve rüzgarlı", base_temp=29.5, amp=7.5, humidity=34.0, wind_ms=5.5, rain_3h_mm=0.0),
        WeatherScenarioDay("Sıcak ve açık", base_temp=28.5, amp=8.0, humidity=36.0, wind_ms=2.8, rain_3h_mm=0.0),
    ),
    "yagisli": (
        WeatherScenarioDay("Bulutlu", base_temp=20.0, amp=5.0, humidity=72.0, wind_ms=2.5, rain_3h_mm=0.0),
        WeatherScenarioDay("Sağanak yağış", base_temp=18.0, amp=3.5, humidity=88.0, wind_ms=4.0, rain_3h_mm=2.5),
        WeatherScenarioDay("Hafif yağmur", base_temp=19.0, amp=4.0, humidity=80.0, wind_ms=2.5, rain_3h_mm=1.0),
        WeatherScenarioDay("Parçalı bulutlu", base_temp=22.0, amp=6.0, humidity=65.0, wind_ms=2.0, rain_3h_mm=0.0),
        WeatherScenarioDay("Kuvvetli yağış", base_temp=17.5, amp=3.5, humidity=90.0, wind_ms=5.0, rain_3h_mm=3.5),
    ),
}


def build_weather_sequence(days: int, profile: str = "degisken") -> List[WeatherScenarioDay]:
    if days < 1:
        raise ValueError("days >= 1 olmalı")
    if profile not in SCENARIO_PRESETS:
        raise KeyError(f"Bilinmeyen iklim profili: '{profile}'. Geçerli: {list(SCENARIO_PRESETS)}")
    pattern = SCENARIO_PRESETS[profile]
    return [pattern[i % len(pattern)] for i in range(days)]


@dataclass(frozen=True)
class FixedScheduleConfig:
    """Klasik sabit takvim sulama ve gübreleme kuralları."""
    irrigation_interval_days: int = 3
    irrigation_gross_mm: float = 28.0
    fertilization_interval_days: int = 7
    fertilizer_npk_kg_da: Tuple[float, float, float] = (2.5, 1.5, 4.0)  # saf N, P2O5, K2O (kg/da)
    start_with_irrigation: bool = True
    start_with_fertilization: bool = True

    def __post_init__(self) -> None:
        if self.irrigation_interval_days < 1 or self.fertilization_interval_days < 1:
            raise ValueError("Sulama ve gübreleme aralıkları >= 1 gün olmalı")
        if self.irrigation_gross_mm < 0 or min(self.fertilizer_npk_kg_da) < 0:
            raise ValueError("Sabit takvim dozları negatif olamaz")

    @classmethod
    def for_crop(cls, crop: str, stage: Optional[str] = None) -> "FixedScheduleConfig":
        c = get_crop(crop)
        st = c.stage(stage) if stage else c.stages[2]
        if c.key == "domates":
            irr_mm = 28.0 if st.key == "ciceklenme" else (20.0 if st.key != "hasat" else 16.0)
            return cls(
                irrigation_interval_days=3,
                irrigation_gross_mm=irr_mm,
                fertilization_interval_days=6,
                fertilizer_npk_kg_da=(2.5, 1.5, 4.5),
            )
        # buğday
        irr_mm = 32.0 if st.key == "ciceklenme" else (24.0 if st.key != "hasat" else 12.0)
        return cls(
            irrigation_interval_days=5,
            irrigation_gross_mm=irr_mm,
            fertilization_interval_days=8,
            fertilizer_npk_kg_da=(3.5, 1.5, 0.5),
        )


def _commercial_kg_from_npk(
    npk_kg_da: Tuple[float, float, float],
    ph: float = 6.5,
    crop: Optional[str | Crop] = None,
) -> float:
    """Saf (N, P2O5, K2O) değerinden eşdeğer toplam ticari gübre (kg/da) hesaplar."""
    n_need, p_need, k_need = npk_kg_da
    total = 0.0
    n_sup = 0.0
    if p_need > 0:
        dap = p_need / calc.FERTILIZERS["DAP (18-46-0)"][1]
        total += dap
        n_sup = dap * calc.FERTILIZERS["DAP (18-46-0)"][0]
    if k_need > 0:
        total += k_need / calc.FERTILIZERS["Potasyum Sülfat (0-0-50)"][2]
    n_rest = n_need - n_sup
    if n_rest > 0:
        src = calc.nitrogen_source_for_ph(crop, ph) if crop is not None else (
            "Amonyum Sülfat (21-0-0)" if ph > 7.5 else "Üre (46-0-0)"
        )
        total += n_rest / calc.FERTILIZERS[src][0]
    return round(total, 2)


@dataclass
class StrategyMetrics:
    name: str
    total_water_net_mm: float = 0.0
    total_water_gross_mm: float = 0.0
    total_water_m3: float = 0.0
    irrigation_count: int = 0
    total_nutrients_kg_da: Dict[str, float] = field(default_factory=lambda: {"N": 0.0, "P2O5": 0.0, "K2O": 0.0})
    total_commercial_fertilizer_kg_da: float = 0.0
    total_commercial_fertilizer_kg: float = 0.0
    fertilization_count: int = 0
    avg_moisture_pct: float = 0.0
    min_moisture_pct: float = 0.0
    max_moisture_pct: float = 0.0
    in_target_range_days: int = 0
    below_min_days: int = 0
    critical_stress_days: int = 0
    above_max_days: int = 0
    moisture_deviation_pct_days: float = 0.0
    drained_water_pct: float = 0.0
    ec_exceed_days: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DayComparison:
    day: int
    sim_date: date
    weather_label: str
    rain_mm: float
    et0_mm: float
    target_min_pct: float
    target_max_pct: float
    critical_pct: float
    smart_moisture_pct: float
    calendar_moisture_pct: float
    smart_irr_gross_mm: float
    calendar_irr_gross_mm: float
    smart_fert_kg_da: float
    calendar_fert_kg_da: float
    smart_ec: float
    calendar_ec: float
    smart_note: str
    calendar_note: str
    decision_diff: str

    @property
    def has_decision_diff(self) -> bool:
        irr_diff = (self.smart_irr_gross_mm > 0) != (self.calendar_irr_gross_mm > 0) or (
            abs(self.smart_irr_gross_mm - self.calendar_irr_gross_mm) >= 3.0
        )
        fert_diff = (self.smart_fert_kg_da > 0) != (self.calendar_fert_kg_da > 0) or (
            abs(self.smart_fert_kg_da - self.calendar_fert_kg_da) >= 1.0
        )
        return irr_diff or fert_diff

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["sim_date"] = self.sim_date.isoformat()
        d["has_decision_diff"] = self.has_decision_diff
        return d


@dataclass(frozen=True)
class ComparisonSummary:
    water_saved_mm: float
    water_saved_m3: float
    water_saved_pct: float
    fertilizer_saved_kg_da: float
    fertilizer_saved_kg: float
    fertilizer_saved_pct: float
    stress_days_reduced: int
    target_days_gained: int
    deviation_reduced_pct_days: float
    drainage_reduced_pct_pts: float
    differing_decision_days: int


@dataclass
class BenchmarkResult:
    crop: str
    crop_name: str
    stage: str
    stage_name: str
    area_da: float
    days: int
    climate_profile: str
    smart: StrategyMetrics
    fixed_calendar: StrategyMetrics
    summary: ComparisonSummary
    daily: List[DayComparison]

    def to_summary_rows(self) -> List[Dict[str, Any]]:
        s, f, sm = self.smart, self.fixed_calendar, self.summary
        return [
            {
                "Metrik": "Toplam Sulama Suyu (brüt mm)",
                "Akıllı Ajan": f"{s.total_water_gross_mm:.1f} mm",
                "Sabit Takvim": f"{f.total_water_gross_mm:.1f} mm",
                "Fark (Ajan Avantajı)": f"{sm.water_saved_mm:+.1f} mm ({sm.water_saved_pct:+.1f}%)",
            },
            {
                "Metrik": f"Toplam Su Hacmi ({self.area_da:g} da)",
                "Akıllı Ajan": f"{s.total_water_m3:.1f} m³",
                "Sabit Takvim": f"{f.total_water_m3:.1f} m³",
                "Fark (Ajan Avantajı)": f"{sm.water_saved_m3:+.1f} m³ tasarruf",
            },
            {
                "Metrik": "Sulama Uygulama Sayısı",
                "Akıllı Ajan": f"{s.irrigation_count} kez",
                "Sabit Takvim": f"{f.irrigation_count} kez",
                "Fark (Ajan Avantajı)": f"{f.irrigation_count - s.irrigation_count:+d} işlem",
            },
            {
                "Metrik": "Toplam Ticari Gübre (kg/da)",
                "Akıllı Ajan": f"{s.total_commercial_fertilizer_kg_da:.2f} kg/da",
                "Sabit Takvim": f"{f.total_commercial_fertilizer_kg_da:.2f} kg/da",
                "Fark (Ajan Avantajı)": f"{sm.fertilizer_saved_kg_da:+.2f} kg/da ({sm.fertilizer_saved_pct:+.1f}%)",
            },
            {
                "Metrik": f"Toplam Ticari Gübre ({self.area_da:g} da)",
                "Akıllı Ajan": f"{s.total_commercial_fertilizer_kg:.1f} kg",
                "Sabit Takvim": f"{f.total_commercial_fertilizer_kg:.1f} kg",
                "Fark (Ajan Avantajı)": f"{sm.fertilizer_saved_kg:+.1f} kg",
            },
            {
                "Metrik": "Saf Besin Toplamı (N / P2O5 / K2O kg/da)",
                "Akıllı Ajan": f"{s.total_nutrients_kg_da['N']:.1f} / {s.total_nutrients_kg_da['P2O5']:.1f} / {s.total_nutrients_kg_da['K2O']:.1f}",
                "Sabit Takvim": f"{f.total_nutrients_kg_da['N']:.1f} / {f.total_nutrients_kg_da['P2O5']:.1f} / {f.total_nutrients_kg_da['K2O']:.1f}",
                "Fark (Ajan Avantajı)": f"{f.fertilization_count - s.fertilization_count:+d} gübreleme",
            },
            {
                "Metrik": "Hedef Nem Aralığında Kalınan Gün",
                "Akıllı Ajan": f"{s.in_target_range_days} / {self.days} gün",
                "Sabit Takvim": f"{f.in_target_range_days} / {self.days} gün",
                "Fark (Ajan Avantajı)": f"{sm.target_days_gained:+d} gün",
            },
            {
                "Metrik": "Kritik Su Stresi Günü",
                "Akıllı Ajan": f"{s.critical_stress_days} gün",
                "Sabit Takvim": f"{f.critical_stress_days} gün",
                "Fark (Ajan Avantajı)": f"{sm.stress_days_reduced:+d} gün azalma",
            },
            {
                "Metrik": "Toplam Eşik Sapması (%.gün)",
                "Akıllı Ajan": f"{s.moisture_deviation_pct_days:.1f}",
                "Sabit Takvim": f"{f.moisture_deviation_pct_days:.1f}",
                "Fark (Ajan Avantajı)": f"{sm.deviation_reduced_pct_days:+.1f} azalma",
            },
            {
                "Metrik": "Derine Sızma / Drenaj Kaybı (%)",
                "Akıllı Ajan": f"%{s.drained_water_pct:.2f}",
                "Sabit Takvim": f"%{f.drained_water_pct:.2f}",
                "Fark (Ajan Avantajı)": f"{sm.drainage_reduced_pct_pts:+.2f} puan azalma",
            },
            {
                "Metrik": "EC Tuzluluk Sınırı Aşımı",
                "Akıllı Ajan": f"{s.ec_exceed_days} gün",
                "Sabit Takvim": f"{f.ec_exceed_days} gün",
                "Fark (Ajan Avantajı)": f"{f.ec_exceed_days - s.ec_exceed_days:+d} gün",
            },
            {
                "Metrik": "Farklı Karar Verilen Gün Sayısı",
                "Akıllı Ajan": "-",
                "Sabit Takvim": "-",
                "Fark (Ajan Avantajı)": f"{sm.differing_decision_days} / {self.days} gün",
            },
        ]

    def to_daily_rows(self) -> List[Dict[str, Any]]:
        return [
            {
                "Gün": d.day,
                "Tarih": d.sim_date.isoformat(),
                "İklim": d.weather_label,
                "Yağış (mm)": d.rain_mm,
                "ET0": d.et0_mm,
                "Ajan Nem (%)": d.smart_moisture_pct,
                "Takvim Nem (%)": d.calendar_moisture_pct,
                "Ajan Sulama (mm)": d.smart_irr_gross_mm,
                "Takvim Sulama (mm)": d.calendar_irr_gross_mm,
                "Ajan Gübre (kg/da)": d.smart_fert_kg_da,
                "Takvim Gübre (kg/da)": d.calendar_fert_kg_da,
                "Karar Farkı": d.decision_diff,
            }
            for d in self.daily
        ]

    def to_chart_series(self) -> Dict[str, List[Dict[str, Any]]]:
        moisture_series: List[Dict[str, Any]] = []
        cum_water_series: List[Dict[str, Any]] = []
        cum_fert_series: List[Dict[str, Any]] = []
        daily_water_bars: List[Dict[str, Any]] = []

        cum_s_w = cum_f_w = 0.0
        cum_s_g = cum_f_g = 0.0
        for d in self.daily:
            cum_s_w += d.smart_irr_gross_mm * self.area_da
            cum_f_w += d.calendar_irr_gross_mm * self.area_da
            cum_s_g += d.smart_fert_kg_da
            cum_f_g += d.calendar_fert_kg_da

            moisture_series.append({
                "Gün": d.day,
                "Akıllı Ajan Nem (%)": d.smart_moisture_pct,
                "Sabit Takvim Nem (%)": d.calendar_moisture_pct,
                "Hedef Alt Sınır (%)": d.target_min_pct,
                "Hedef Üst Sınır (%)": d.target_max_pct,
                "Kritik Stres Sınırı (%)": d.critical_pct,
            })
            cum_water_series.append({
                "Gün": d.day,
                "Akıllı Ajan Kümülatif Su (m³)": round(cum_s_w, 2),
                "Sabit Takvim Kümülatif Su (m³)": round(cum_f_w, 2),
            })
            cum_fert_series.append({
                "Gün": d.day,
                "Akıllı Ajan Kümülatif Gübre (kg/da)": round(cum_s_g, 2),
                "Sabit Takvim Kümülatif Gübre (kg/da)": round(cum_f_g, 2),
            })
            daily_water_bars.append({
                "Gün": d.day,
                "Akıllı Ajan (mm)": d.smart_irr_gross_mm,
                "Sabit Takvim (mm)": d.calendar_irr_gross_mm,
                "Yağış (mm)": d.rain_mm,
            })
        return {
            "moisture": moisture_series,
            "cumulative_water": cum_water_series,
            "cumulative_fertilizer": cum_fert_series,
            "daily_water": daily_water_bars,
        }

    def to_svg_moisture_chart(self, width: int = 820, height: int = 300) -> str:
        """Harici çizim kütüphanesi gerektirmeyen, hedef nem bandı ve yağışlı SVG karşılaştırma grafiği."""
        if not self.daily:
            return ""
        pad_l, pad_r, pad_t, pad_b = 52, 24, 28, 42
        pw = width - pad_l - pad_r
        ph = height - pad_t - pad_b
        y_min, y_max = 5.0, 45.0

        def x_of(idx: int) -> float:
            if len(self.daily) == 1:
                return pad_l + pw / 2
            return pad_l + (idx / (len(self.daily) - 1)) * pw

        def y_of(val: float) -> float:
            clamped = max(y_min, min(y_max, val))
            return pad_t + ph - ((clamped - y_min) / (y_max - y_min)) * ph

        d0 = self.daily[0]
        band_top = y_of(d0.target_max_pct)
        band_bot = y_of(d0.target_min_pct)
        crit_y = y_of(d0.critical_pct)

        smart_pts = " ".join(f"{x_of(i):.1f},{y_of(d.smart_moisture_pct):.1f}" for i, d in enumerate(self.daily))
        cal_pts = " ".join(f"{x_of(i):.1f},{y_of(d.calendar_moisture_pct):.1f}" for i, d in enumerate(self.daily))

        grid_lines = []
        for tick in (10, 20, 30, 40):
            gy = y_of(tick)
            grid_lines.append(
                f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
                f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">%{tick}</text>'
            )

        rain_bars = []
        bar_w = max(6.0, min(18.0, pw / max(len(self.daily) * 2, 1)))
        for i, d in enumerate(self.daily):
            if d.rain_mm > 0:
                bh = min(ph * 0.45, (d.rain_mm / 30.0) * (ph * 0.45))
                bx = x_of(i) - bar_w / 2
                by = pad_t + ph - bh
                rain_bars.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                    f'fill="#60a5fa" opacity="0.35"><title>Gün {d.day}: {d.rain_mm} mm yağış</title></rect>'
                )

        x_labels = []
        step = max(1, len(self.daily) // 10)
        for i, d in enumerate(self.daily):
            if i % step == 0 or i == len(self.daily) - 1:
                x_labels.append(
                    f'<text x="{x_of(i):.1f}" y="{height - 14}" text-anchor="middle" font-size="11" fill="#4b5563">G{d.day}</text>'
                )

        return (
            f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            f'style="background:#ffffff;border:1px solid #e5e7eb;border-radius:8px;font-family:sans-serif">'
            f'<rect x="{pad_l}" y="{band_top:.1f}" width="{pw}" height="{max(1.0, band_bot - band_top):.1f}" '
            f'fill="#dcfce7" opacity="0.7"/>'
            + "".join(grid_lines)
            + "".join(rain_bars)
            + f'<line x1="{pad_l}" y1="{crit_y:.1f}" x2="{width - pad_r}" y2="{crit_y:.1f}" '
            f'stroke="#ef4444" stroke-width="1.5" stroke-dasharray="5,4"/>'
            f'<polyline fill="none" stroke="#f59e0b" stroke-width="2.4" stroke-dasharray="6,3" points="{cal_pts}"/>'
            f'<polyline fill="none" stroke="#16a34a" stroke-width="2.8" points="{smart_pts}"/>'
            + "".join(x_labels)
            + f'<text x="{pad_l + 6}" y="{pad_t - 9}" font-size="12" font-weight="bold" fill="#111827">'
            f'Toprak Nemi Seyri: Akıllı Ajan (yeşil düz) vs Sabit Takvim (turuncu kesikli) | '
            f'Yeşil bant: hedef aralık, Kırmızı: kritik sınır, Mavi çubuk: yağış</text>'
            f'</svg>'
        )

    def to_markdown(self) -> str:
        lines: List[str] = []
        lines.append(
            f"# Akıllı Ajan vs Sabit Takvim Karşılaştırma Raporu ({self.crop_name} - {self.stage_name}, {self.days} Gün)"
        )
        lines.append(f"**Alan:** {self.area_da:g} da | **İklim Profili:** `{self.climate_profile}`\n")
        lines.append("## Özet Kıyaslama Tablosu")
        lines.append("| Metrik | Akıllı Ajan | Sabit Takvim | Fark (Ajan Avantajı) |")
        lines.append("|---|---|---|---|")
        for row in self.to_summary_rows():
            lines.append(
                f"| {row['Metrik']} | {row['Akıllı Ajan']} | {row['Sabit Takvim']} | {row['Fark (Ajan Avantajı)']} |"
            )

        lines.append("\n## Günlük Toprak Nemi ve Karar Karşılaştırması")
        lines.append(
            "| Gün | İklim | Yağış | Ajan Nem | Takvim Nem | Ajan Su (mm) | Takvim Su (mm) | Ajan Gübre | Takvim Gübre | Karar Farkı |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for d in self.daily:
            lines.append(
                f"| {d.day} | {d.weather_label} | {d.rain_mm:g} | %{d.smart_moisture_pct:.1f} | "
                f"%{d.calendar_moisture_pct:.1f} | {d.smart_irr_gross_mm:g} | {d.calendar_irr_gross_mm:g} | "
                f"{d.smart_fert_kg_da:g} | {d.calendar_fert_kg_da:g} | {d.decision_diff} |"
            )
        return "\n".join(lines) + "\n"


def _describe_diff(
    rain_mm: float,
    smart_irr: float,
    cal_irr: float,
    smart_fert: float,
    cal_fert: float,
    smart_note: str,
) -> str:
    diffs: List[str] = []
    if smart_irr == 0 and cal_irr > 0:
        if rain_mm >= 5.0:
            diffs.append("Yağış nedeniyle ajan sulamayı atladı, sabit takvim suladı")
        else:
            diffs.append("Toprak nemi yeterli/cooldown; ajan sulamadı, takvim suladı")
    elif smart_irr > 0 and cal_irr == 0:
        diffs.append("Nem düştüğü için ajan suladı, sabit takvim gününü bekledi")
    elif smart_irr > 0 and cal_irr > 0 and abs(smart_irr - cal_irr) >= 3.0:
        diffs.append(f"Doz farkı: ajan {smart_irr:g} mm, takvim {cal_irr:g} mm")

    if smart_fert == 0 and cal_fert > 0:
        if "ertelendi" in smart_note:
            diffs.append("Yoğun yağışta ajan gübreyi erteledi (yıkanma önlendi)")
        elif "bastırıldı" in smart_note:
            diffs.append("Cooldown/yeterli NPK nedeniyle ajan gübreyi bastırdı")
        else:
            diffs.append("Ajan gübre vermedi, takvim gübreledi")
    elif smart_fert > 0 and cal_fert == 0:
        diffs.append("Ajan besin ihtiyacına göre gübreledi")

    return "; ".join(diffs) if diffs else "Uyumlu karar"


def _deviation(moisture: float, stage: Stage) -> float:
    if moisture < stage.moisture_min:
        return stage.moisture_min - moisture
    if moisture > stage.moisture_max:
        return moisture - stage.moisture_max
    return 0.0


def run_benchmark(
    crop: str = "domates",
    stage: str = "ciceklenme",
    days: int = 21,
    area_da: float = 5.0,
    climate_profile: str = "degisken",
    weather_sequence: Optional[Sequence[WeatherScenarioDay]] = None,
    fixed_schedule: Optional[FixedScheduleConfig] = None,
    cooldown_config: Optional[CooldownConfig] = None,
    irrigation_efficiency: float = 0.90,
    initial_moisture: Optional[float] = None,
    initial_npk: Optional[Tuple[float, float, float]] = None,
    initial_ec: float = 1.3,
    initial_ph: float = 6.5,
    start_date: Optional[date] = None,
    seed: int = 42,
) -> BenchmarkResult:
    """Akıllı ajan iş akışı ile sabit takvim yaklaşımını ikiz simülatörler üzerinde kıyaslar."""
    if days < 1:
        raise ValueError("days >= 1 olmalı")
    if area_da <= 0:
        raise ValueError("area_da > 0 olmalı")

    crop_obj: Crop = get_crop(crop)
    stage_obj: Stage = crop_obj.stage(stage)
    seq = list(weather_sequence) if weather_sequence is not None else build_weather_sequence(days, climate_profile)
    if len(seq) < days:
        seq = [seq[i % len(seq)] for i in range(days)]

    sched = fixed_schedule or FixedScheduleConfig.for_crop(crop_obj.key, stage_obj.key)
    cd_cfg = cooldown_config or CooldownConfig(
        irrigation_cooldown_hours=24.0,
        fertilization_cooldown_hours=120.0,
    )
    s_date = start_date or date(2026, 7, 1)
    start_dt = datetime.combine(s_date, datetime.min.time())

    init_m = initial_moisture if initial_moisture is not None else (stage_obj.moisture_min + 1.0)
    opt_n, opt_p, opt_k = crop_obj.npk_optimal_ppm
    init_npk = initial_npk if initial_npk is not None else (opt_n * 0.75, opt_p * 0.75, opt_k * 0.75)

    # İkiz simülatörler: aynı fizik parametreleri ve aynı rastgele tohum
    root_depth_m = calc.root_depth(crop_obj, stage_obj.key)
    sensor_cfg = SensorConfig(field_capacity=38.0, wilting_point=8.0, root_depth_m=root_depth_m)
    smart_sim = SoilSensorSimulator(
        initial_moisture=init_m, npk=init_npk, ec=initial_ec, ph=initial_ph,
        start=start_dt, config=sensor_cfg, seed=seed,
    )
    cal_sim = SoilSensorSimulator(
        initial_moisture=init_m, npk=init_npk, ec=initial_ec, ph=initial_ph,
        start=start_dt, config=replace(sensor_cfg), seed=seed,
    )

    field_cfg = FieldConfig(
        crop=crop_obj.key,
        stage=stage_obj.key,
        area_da=area_da,
        irrigation_efficiency=irrigation_efficiency,
    )
    pipe = AgriPipeline(
        field_cfg,
        sensor_source=SimulatedSensorSource(smart_sim, hours=24, step_minutes=60),
        vector_store=None,
        llm=None,
        log_store=None,
        require_approval=False,
        cooldown_config=cd_cfg,
    )

    smart_m = StrategyMetrics(name="Akıllı Ajan")
    cal_m = StrategyMetrics(name="Sabit Takvim")
    daily_records: List[DayComparison] = []
    smart_moist_list: List[float] = []
    cal_moist_list: List[float] = []

    cal_comm_per_app = _commercial_kg_from_npk(sched.fertilizer_npk_kg_da, initial_ph, crop=crop_obj)

    for idx in range(days):
        cur_date = s_date + timedelta(days=idx)
        w_day = seq[idx]
        # Her iki simülatörün günlük sıcaklık ortalamasını senaryoyla eşitle
        smart_sim.cfg = replace(smart_sim.cfg, temp_mean=w_day.base_temp, temp_amp=w_day.amp)
        cal_sim.cfg = replace(cal_sim.cfg, temp_mean=w_day.base_temp, temp_amp=w_day.amp)

        # 1) Akıllı Ajan Günü (24 saat sensör okuması + karar + uygulama)
        pipe.weather = w_day.to_weather_service()
        rep = pipe.run(report_date=cur_date, apply_actions=True)

        s_moist = rep.sensor.moisture_pct if rep.sensor else round(smart_sim.moisture, 2)
        s_ec = rep.sensor.ec_ds_m if rep.sensor else round(smart_sim.ec, 3)

        # Ajanın gerçekten uyguladığı sulama ve gübre miktarını belirle
        cd_irr = rep.cooldown_for("sulama")
        irr_applied = bool(rep.irrigation and rep.irrigation["irrigate"] and not (cd_irr and cd_irr.suppressed))
        s_irr_gross = float(rep.irrigation["gross_mm"]) if irr_applied else 0.0
        s_irr_net = float(rep.irrigation["net_mm"]) if irr_applied else 0.0

        postponed = bool(rep.climate and rep.climate.postpone_fertilization)
        cd_fert = rep.cooldown_for("gubreleme")
        fert_has_prod = bool(rep.fertilization and rep.fertilization["products_kg_da"])
        fert_applied = fert_has_prod and not postponed and not (cd_fert and cd_fert.suppressed)
        if fert_applied and rep.fertilization:
            s_fert_comm = round(sum(rep.fertilization["products_kg_da"].values()), 2)
            s_nuts = rep.fertilization["nutrients_kg_da"]
        else:
            s_fert_comm = 0.0
            s_nuts = {"N": 0.0, "P2O5": 0.0, "K2O": 0.0}

        s_notes: List[str] = []
        if s_irr_gross > 0:
            s_notes.append(f"sulama {s_irr_gross:g} mm")
        elif cd_irr and cd_irr.suppressed:
            s_notes.append("sulama bastırıldı(cooldown)")
        if s_fert_comm > 0:
            s_notes.append(f"gübre {s_fert_comm:g} kg/da")
        elif postponed and fert_has_prod:
            s_notes.append("gübre ertelendi(yağış)")
        elif cd_fert and cd_fert.suppressed:
            s_notes.append("gübre bastırıldı(cooldown)")
        smart_note = ", ".join(s_notes) or "beklemede"

        # 2) Sabit Takvim Günü (aynı 24 saat sensör adımı + takvim kuralı)
        cal_readings = list(cal_sim.run(24, 60))
        c_moist = round(cal_readings[-1]["moisture"], 2)
        c_ec = round(cal_readings[-1]["ec"], 3)

        do_cal_irr = (idx % sched.irrigation_interval_days == 0) if sched.start_with_irrigation else (
            (idx + 1) % sched.irrigation_interval_days == 0
        )
        do_cal_fert = (idx % sched.fertilization_interval_days == 0) if sched.start_with_fertilization else (
            (idx + 1) % sched.fertilization_interval_days == 0
        )

        c_irr_gross = sched.irrigation_gross_mm if do_cal_irr else 0.0
        c_irr_net = round(c_irr_gross * irrigation_efficiency, 2)
        if c_irr_net > 0:
            cal_sim.irrigate(c_irr_net)

        if do_cal_fert and sum(sched.fertilizer_npk_kg_da) > 0:
            fn, fp_v, fk = sched.fertilizer_npk_kg_da
            cal_sim.fertilize(fn, fp_v, fk)
            c_fert_comm = cal_comm_per_app
            c_nuts = {"N": fn, "P2O5": fp_v, "K2O": fk}
        else:
            c_fert_comm = 0.0
            c_nuts = {"N": 0.0, "P2O5": 0.0, "K2O": 0.0}

        c_notes: List[str] = []
        if c_irr_gross > 0:
            c_notes.append(f"takvim sulama {c_irr_gross:g} mm")
        if c_fert_comm > 0:
            c_notes.append(f"takvim gübre {c_fert_comm:g} kg/da")
        cal_note = ", ".join(c_notes) or "takvim dışı gün"

        # 3) Doğal yağış her iki tarlaya da eşit sızar (pompalanan sulama suyuna eklenmez)
        rain_mm = w_day.daily_rain_mm
        if rain_mm > 0:
            peff = calc.effective_rainfall(rain_mm)
            smart_sim.pending_mm += peff
            cal_sim.pending_mm += peff

        # 4) Metrik biriktirme
        smart_moist_list.append(s_moist)
        cal_moist_list.append(c_moist)

        smart_m.total_water_net_mm += s_irr_net
        smart_m.total_water_gross_mm += s_irr_gross
        smart_m.irrigation_count += int(s_irr_gross > 0)
        for k_nut in ("N", "P2O5", "K2O"):
            smart_m.total_nutrients_kg_da[k_nut] = round(smart_m.total_nutrients_kg_da[k_nut] + float(s_nuts[k_nut]), 2)
        smart_m.total_commercial_fertilizer_kg_da += s_fert_comm
        smart_m.fertilization_count += int(s_fert_comm > 0)

        cal_m.total_water_net_mm += c_irr_net
        cal_m.total_water_gross_mm += c_irr_gross
        cal_m.irrigation_count += int(c_irr_gross > 0)
        for k_nut in ("N", "P2O5", "K2O"):
            cal_m.total_nutrients_kg_da[k_nut] = round(cal_m.total_nutrients_kg_da[k_nut] + float(c_nuts[k_nut]), 2)
        cal_m.total_commercial_fertilizer_kg_da += c_fert_comm
        cal_m.fertilization_count += int(c_fert_comm > 0)

        for m_val, ec_val, metrics in ((s_moist, s_ec, smart_m), (c_moist, c_ec, cal_m)):
            if stage_obj.moisture_min <= m_val <= stage_obj.moisture_max:
                metrics.in_target_range_days += 1
            if m_val < stage_obj.moisture_min:
                metrics.below_min_days += 1
            if m_val < crop_obj.critical_moisture:
                metrics.critical_stress_days += 1
            if m_val > stage_obj.moisture_max:
                metrics.above_max_days += 1
            metrics.moisture_deviation_pct_days += _deviation(m_val, stage_obj)
            if ec_val >= crop_obj.ec_max:
                metrics.ec_exceed_days += 1

        et0_val = rep.climate.et0_mm if rep.climate else 0.0
        daily_records.append(
            DayComparison(
                day=idx + 1,
                sim_date=cur_date,
                weather_label=w_day.label,
                rain_mm=rain_mm,
                et0_mm=et0_val,
                target_min_pct=stage_obj.moisture_min,
                target_max_pct=stage_obj.moisture_max,
                critical_pct=crop_obj.critical_moisture,
                smart_moisture_pct=round(s_moist, 2),
                calendar_moisture_pct=round(c_moist, 2),
                smart_irr_gross_mm=round(s_irr_gross, 2),
                calendar_irr_gross_mm=round(c_irr_gross, 2),
                smart_fert_kg_da=round(s_fert_comm, 2),
                calendar_fert_kg_da=round(c_fert_comm, 2),
                smart_ec=round(s_ec, 3),
                calendar_ec=round(c_ec, 3),
                smart_note=smart_note,
                calendar_note=cal_note,
                decision_diff=_describe_diff(rain_mm, s_irr_gross, c_irr_gross, s_fert_comm, c_fert_comm, smart_note),
            )
        )

    # Son yuvarlamalar ve özet farklar
    for metrics, m_list, sim_obj in ((smart_m, smart_moist_list, smart_sim), (cal_m, cal_moist_list, cal_sim)):
        metrics.total_water_net_mm = round(metrics.total_water_net_mm, 2)
        metrics.total_water_gross_mm = round(metrics.total_water_gross_mm, 2)
        metrics.total_water_m3 = round(metrics.total_water_gross_mm * area_da, 2)
        metrics.total_commercial_fertilizer_kg_da = round(metrics.total_commercial_fertilizer_kg_da, 2)
        metrics.total_commercial_fertilizer_kg = round(metrics.total_commercial_fertilizer_kg_da * area_da, 2)
        metrics.avg_moisture_pct = round(sum(m_list) / len(m_list), 2)
        metrics.min_moisture_pct = round(min(m_list), 2)
        metrics.max_moisture_pct = round(max(m_list), 2)
        metrics.moisture_deviation_pct_days = round(metrics.moisture_deviation_pct_days, 2)
        metrics.drained_water_pct = round(sim_obj.total_drained_pct, 2)

    w_saved_mm = round(cal_m.total_water_gross_mm - smart_m.total_water_gross_mm, 2)
    w_saved_m3 = round(cal_m.total_water_m3 - smart_m.total_water_m3, 2)
    w_saved_pct = round((w_saved_mm / cal_m.total_water_gross_mm) * 100.0, 1) if cal_m.total_water_gross_mm > 0 else 0.0

    f_saved_da = round(cal_m.total_commercial_fertilizer_kg_da - smart_m.total_commercial_fertilizer_kg_da, 2)
    f_saved_kg = round(cal_m.total_commercial_fertilizer_kg - smart_m.total_commercial_fertilizer_kg, 2)
    f_saved_pct = (
        round((f_saved_da / cal_m.total_commercial_fertilizer_kg_da) * 100.0, 1)
        if cal_m.total_commercial_fertilizer_kg_da > 0
        else 0.0
    )

    summary = ComparisonSummary(
        water_saved_mm=w_saved_mm,
        water_saved_m3=w_saved_m3,
        water_saved_pct=w_saved_pct,
        fertilizer_saved_kg_da=f_saved_da,
        fertilizer_saved_kg=f_saved_kg,
        fertilizer_saved_pct=f_saved_pct,
        stress_days_reduced=cal_m.critical_stress_days - smart_m.critical_stress_days,
        target_days_gained=smart_m.in_target_range_days - cal_m.in_target_range_days,
        deviation_reduced_pct_days=round(cal_m.moisture_deviation_pct_days - smart_m.moisture_deviation_pct_days, 2),
        drainage_reduced_pct_pts=round(cal_m.drained_water_pct - smart_m.drained_water_pct, 2),
        differing_decision_days=sum(1 for d in daily_records if d.has_decision_diff),
    )

    return BenchmarkResult(
        crop=crop_obj.key,
        crop_name=crop_obj.name,
        stage=stage_obj.key,
        stage_name=stage_obj.name,
        area_da=area_da,
        days=days,
        climate_profile=climate_profile,
        smart=smart_m,
        fixed_calendar=cal_m,
        summary=summary,
        daily=daily_records,
    )


if __name__ == "__main__":
    import argparse
    import sys

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    ap = argparse.ArgumentParser(description="Akıllı Ajan vs Sabit Takvim Karşılaştırma Simülasyonu")
    ap.add_argument("--crop", default="domates", choices=["domates", "bugday"])
    ap.add_argument("--stage", default="ciceklenme", choices=["ekim", "gelisim", "ciceklenme", "hasat"])
    ap.add_argument("--days", type=int, default=21)
    ap.add_argument("--area", type=float, default=5.0)
    ap.add_argument("--profile", default="degisken", choices=list(SCENARIO_PRESETS))
    args = ap.parse_args()

    res = run_benchmark(crop=args.crop, stage=args.stage, days=args.days, area_da=args.area, climate_profile=args.profile)
    print(res.to_markdown())
