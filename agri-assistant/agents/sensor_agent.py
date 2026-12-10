"""Sensör Analiz Ajanı: ham IoT okumaları -> doğrulama, yumuşatma, trend, durum ve anomali analizi."""
from __future__ import annotations

import statistics
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pydantic import ValidationError

from agents.base import COMMON_RULES, BaseAgent
from agents.schemas import ParameterStatus, SensorAssessment, SensorNarrative, SensorReading
from data.crops import get_crop

SMOOTH_WINDOW = 5          # son N okumanın medyanı (gürültü bastırma)
SPIKE_PCT = 15.0           # ardışık okumalar arası ani nem değişimi eşiği
STUCK_MIN_READINGS = 6
STUCK_STD = 0.01
NUTRIENT_LOW, NUTRIENT_HIGH = 0.7, 1.5   # optimal oranına göre


def _slope_per_hour(readings: Sequence[SensorReading]) -> float:
    """Zaman damgalı okumalarda nemin doğrusal regresyon eğimi (%/saat)."""
    pts = [(r.timestamp, r.moisture) for r in readings if r.timestamp is not None]
    if len(pts) < 2:
        return 0.0
    t0 = pts[0][0]
    xs = [(t - t0).total_seconds() / 3600 for t, _ in pts]
    ys = [m for _, m in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return 0.0 if den == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


class SensorAgent(BaseAgent[SensorAssessment]):
    name = "sensor_ajani"
    system_prompt = COMMON_RULES + (
        " Görevin: toprak sensörü analiz sonuçlarını (nem, NPK, EC, pH, anomaliler) ürün ve evreye göre "
        "yorumlamak ve olası nedenleri belirtmek.")

    def assess(self, readings: Sequence[Mapping[str, Any]], crop: str, stage: str) -> SensorAssessment:
        c = get_crop(crop)
        s = c.stage(stage)
        valid: List[SensorReading] = []
        invalid = 0
        for r in readings:
            try:
                valid.append(SensorReading.model_validate(dict(r)))
            except (ValidationError, TypeError, ValueError):
                invalid += 1
        if not valid:
            raise ValueError("Geçerli sensör okuması yok")
        valid.sort(key=lambda r: r.timestamp or datetime.min)

        window = valid[-SMOOTH_WINDOW:]
        med = lambda attr: statistics.median(getattr(r, attr) for r in window)
        m, n, p, k, ec, ph = (med(a) for a in ("moisture", "n", "p", "k", "ec", "ph"))
        slope_h = _slope_per_hour(valid[-24:])

        anomalies: List[str] = []
        if invalid:
            anomalies.append(f"{invalid} geçersiz (fiziksel sınır dışı) okuma atlandı.")
        moist = [r.moisture for r in valid]
        jumps = [abs(b - a) for a, b in zip(moist, moist[1:])]
        if jumps and max(jumps) > SPIKE_PCT:
            anomalies.append(f"Ani nem değişimi (%{max(jumps):.1f}): sulama veya sensör arızası olabilir.")
        if len(moist) >= STUCK_MIN_READINGS and statistics.pstdev(moist[-STUCK_MIN_READINGS:]) < STUCK_STD:
            anomalies.append("Nem değeri değişmiyor: sensör donmuş/arızalı olabilir.")
        quality = "supheli" if (invalid or len(valid) < 3 or any("arız" in a for a in anomalies)) else "iyi"

        if m < c.critical_moisture:
            water = "kritik"
        elif m < s.moisture_min:
            water = "dusuk"
        elif m > s.moisture_max + 2:
            water = "fazla"
        else:
            water = "yeterli"
        hours_to_critical: Optional[float] = None
        if slope_h < 0 and m > c.critical_moisture:
            hours_to_critical = round((m - c.critical_moisture) / -slope_h, 1)

        opt_n, opt_p, opt_k = c.npk_optimal_ppm
        params: List[ParameterStatus] = []
        for name, val, opt in (("N", n, opt_n), ("P", p, opt_p), ("K", k, opt_k)):
            ratio = val / opt
            st = "dusuk" if ratio < NUTRIENT_LOW else "yuksek" if ratio > NUTRIENT_HIGH else "normal"
            params.append(ParameterStatus(name=name, value=round(val, 2), unit="mg/kg", status=st,
                                          target=f"{opt * NUTRIENT_LOW:.0f}-{opt * NUTRIENT_HIGH:.0f}"))
        params.append(ParameterStatus(name="EC", value=round(ec, 3), unit="dS/m",
                                      status="yuksek" if ec >= 0.8 * c.ec_max else "normal",
                                      target=f"< {0.8 * c.ec_max:.1f}"))
        lo, hi = c.ph_range
        params.append(ParameterStatus(name="pH", value=round(ph, 2), unit="",
                                      status="dusuk" if ph < lo else "yuksek" if ph > hi else "normal",
                                      target=f"{lo}-{hi}"))

        off = [f"{x.name} {x.status}" for x in params if x.status != "normal"]
        summary = (f"Toprak nemi %{m:.1f} ({water}; evre hedefi %{s.moisture_min:g}-%{s.moisture_max:g}), "
                   f"trend {slope_h * 24:+.1f} %/gün"
                   + (f", kritik seviyeye ~{hours_to_critical:.0f} saat" if hours_to_critical is not None else "")
                   + f". Besin/kimya: {', '.join(off) if off else 'tüm parametreler normal'}."
                   + (f" Anomali: {' '.join(anomalies)}" if anomalies else ""))

        return SensorAssessment(
            crop=c.key, stage=s.key, reading_count=len(valid), latest_timestamp=valid[-1].timestamp,
            moisture_pct=round(m, 2), moisture_trend_pct_per_day=round(slope_h * 24, 2), water_status=water,
            hours_to_critical=hours_to_critical, n_ppm=round(n, 2), p_ppm=round(p, 2), k_ppm=round(k, 2),
            ec_ds_m=round(ec, 3), ph=round(ph, 2), parameters=params, anomalies=anomalies,
            data_quality=quality, summary=summary,
        )

    @staticmethod
    def _merge(base: SensorAssessment, n: SensorNarrative) -> SensorAssessment:
        notes = base.notes + [f"Olası neden: {c.strip()}" for c in n.possible_causes if c.strip()]
        return base.model_copy(update={"summary": n.summary.strip() or base.summary, "notes": notes})

    def run(self, readings: Sequence[Mapping[str, Any]], crop: str, stage: str) -> SensorAssessment:
        base = self.assess(readings, crop, stage)
        payload = {"urun": crop, "evre": stage,
                   "sensor_analizi": base.model_dump(exclude={"generated_by", "notes"})}
        return self._enrich(base, SensorNarrative, payload, self._merge)
