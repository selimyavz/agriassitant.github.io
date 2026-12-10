"""İklim Ajanı: hava durumu + tahmin -> ET0, yağış, ürün/evreye özgü iklim riskleri."""
from __future__ import annotations

from typing import List, Optional, Sequence

from agents.base import COMMON_RULES, BaseAgent
from agents.schemas import ClimateAssessment, ClimateNarrative, RiskFlag
from data.crops import get_crop
from tools import calculator as calc
from tools.weather import WeatherData

# Ürüne özgü sıcaklık eşikleri (°C) - rehber dokümanlarla uyumlu
HEAT_THRESHOLD = {"domates": {"default": 35.0}, "bugday": {"default": 35.0, "ciceklenme": 30.0}}
TOMATO_POLLINATION_MIN = 10.0
HEAVY_RAIN_MM = 15.0
VERY_HEAVY_RAIN_MM = 30.0
HIGH_WIND_2M = 5.0
HIGH_ET0 = 7.0


class ClimateAgent(BaseAgent[ClimateAssessment]):
    name = "iklim_ajani"
    system_prompt = COMMON_RULES + (
        " Görevin: verilen hava durumu özetini ve kural tabanlı riskleri, seçili ürün ve gelişim evresi "
        "açısından yorumlamak; sulama zamanlaması önermek.")

    # ---- deterministik kısım ----
    def assess(self, current: WeatherData, forecast: Sequence[WeatherData], crop: str, stage: str,
               latitude: float, day_of_year: int, elevation_m: float = 0.0) -> ClimateAssessment:
        c = get_crop(crop)
        s = c.stage(stage)
        points: List[WeatherData] = list(forecast) or [current]
        everything = [current] + points

        tmin = min(p.temp_min_c if p.temp_min_c is not None else p.temp_c for p in everything)
        tmax = max(p.temp_max_c if p.temp_max_c is not None else p.temp_c for p in everything)
        rh = sum(p.humidity for p in points) / len(points)
        wind10 = sum(p.wind_ms for p in points) / len(points)
        u2 = calc.wind_speed_2m(wind10, 10.0)
        rain = sum(p.rain_mm for p in points)
        notes: List[str] = []

        try:
            et0 = calc.et0_penman_monteith(tmin, tmax, u2, latitude, day_of_year, elevation_m, rh_mean=rh)
            method = "FAO-56 Penman-Monteith (Rs: Hargreaves tahmini)"
        except (ValueError, TypeError) as e:
            et0 = calc.et0_hargreaves(tmin, tmax, latitude, day_of_year)
            method = "Hargreaves"
            notes.append(f"Penman-Monteith hesaplanamadı ({e}); Hargreaves kullanıldı.")

        risks: List[RiskFlag] = []
        heat = HEAT_THRESHOLD[c.key].get(s.key, HEAT_THRESHOLD[c.key]["default"])
        if tmax >= heat:
            risks.append(RiskFlag(code="HEAT_STRESS", severity="yuksek" if tmax >= heat + 3 else "orta",
                                  message=f"Maksimum sıcaklık {tmax:.1f} °C ≥ {heat:.0f} °C: sıcaklık stresi riski."))
        if tmin <= 0:
            sev = "yuksek" if (c.key == "domates" or s.key == "ciceklenme") else "dusuk"
            risks.append(RiskFlag(code="FROST", severity=sev, message=f"Minimum sıcaklık {tmin:.1f} °C: don riski."))
        elif c.key == "domates" and s.key == "ciceklenme" and tmin < TOMATO_POLLINATION_MIN:
            risks.append(RiskFlag(code="LOW_TEMP_POLLINATION", severity="orta",
                                  message=f"Gece sıcaklığı {tmin:.1f} °C < 10 °C: tozlaşma ve meyve tutumu bozulabilir."))
        if rain >= HEAVY_RAIN_MM:
            risks.append(RiskFlag(code="HEAVY_RAIN", severity="yuksek" if rain >= VERY_HEAVY_RAIN_MM else "orta",
                                  message=f"24 saatte {rain:.1f} mm yağış bekleniyor: azot yıkanması riski."))
        if u2 >= HIGH_WIND_2M:
            risks.append(RiskFlag(code="HIGH_WIND", severity="orta",
                                  message=f"Rüzgar {u2:.1f} m/s: yağmurlama sulama ve yaprak gübresi ertelenmeli."))
        if et0 >= HIGH_ET0:
            risks.append(RiskFlag(code="HIGH_ET", severity="orta",
                                  message=f"ET0 {et0:.1f} mm/gün: yüksek buharlaşma talebi."))

        codes = {r.code for r in risks}
        if codes & {"HEAT_STRESS", "HIGH_ET"}:
            timing = "Sabah 05:00-08:00 (buharlaşma kaybını azaltmak için); gerekirse akşam ikinci uygulama."
        elif rain >= 5:
            timing = "Yağış sonrasında sensör nemi kontrol edilerek karar verilmeli."
        elif "FROST" in codes:
            timing = "Öğle saatlerinde (don riskli soğuk saatlerden kaçınılmalı)."
        else:
            timing = "Sabah erken saatler (06:00-09:00)."

        risk_txt = "; ".join(r.message for r in risks) if risks else "belirgin iklim riski yok"
        summary = (f"Önümüzdeki 24 saatte sıcaklık {tmin:.1f}-{tmax:.1f} °C, ortalama nem %{rh:.0f}, "
                   f"beklenen yağış {rain:.1f} mm, ET0 {et0:.2f} mm/gün. Riskler: {risk_txt}.")
        if current.is_fallback:
            notes.append("Gerçek hava durumu alınamadı; simüle (mock) veri kullanıldı.")

        return ClimateAssessment(
            data_source=current.source, is_fallback_data=current.is_fallback,
            temp_min_c=round(tmin, 1), temp_max_c=round(tmax, 1), humidity_mean=round(rh, 1),
            wind_2m_ms=round(u2, 2), rain_forecast_mm=round(rain, 2),
            effective_rain_mm=round(calc.effective_rainfall(rain), 2), et0_mm=round(et0, 2),
            et0_method=method, risks=risks, postpone_fertilization=rain >= HEAVY_RAIN_MM,
            irrigation_timing=timing, summary=summary, notes=notes,
        )

    # ---- LLM zenginleştirme ----
    @staticmethod
    def _merge(base: ClimateAssessment, n: ClimateNarrative) -> ClimateAssessment:
        extra = [RiskFlag(code="DIGER", severity="dusuk", message=t.strip()) for t in n.additional_risks if t.strip()]
        return base.model_copy(update={
            "summary": n.summary.strip() or base.summary,
            "irrigation_timing": n.irrigation_timing.strip() or base.irrigation_timing,
            "risks": base.risks + extra,
        })

    def run(self, current: WeatherData, forecast: Sequence[WeatherData], crop: str, stage: str,
            latitude: float, day_of_year: int, elevation_m: float = 0.0) -> ClimateAssessment:
        base = self.assess(current, forecast, crop, stage, latitude, day_of_year, elevation_m)
        payload = {"urun": crop, "evre": stage, "kural_tabanli_degerlendirme": base.model_dump(
            exclude={"generated_by", "notes"})}
        return self._enrich(base, ClimateNarrative, payload, self._merge)
