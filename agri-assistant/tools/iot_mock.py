"""IoT toprak sensörü simülasyonu.

Model (her adım dt saat):
  * Günlük sıcaklık:   T(h) = T_ort + T_genlik * sin(2π (h-9)/24)  (maks. ~15:00)
  * Buharlaşma indeksi: E(h) = 0.5 (1 + sin(2π (h-9)/24)) -> sinüzoidal, gece ~0, öğleden sonra 1
  * Nem kaybı:         dM = -baz_kayıp * (0.1 + 0.9 E) * (1 + 0.04 (T-20)) * dt
  * Sulama:            verilen su (mm) önce "yüzey havuzuna" girer, ardından birinci derece
                       kinetikle (zaman sabiti tau) toprağa sızar -> kademeli doygunluk artışı.
                       Tarla kapasitesi üstü fazlalık drenaj ile kaybolur.
  * Gürültü:           her ölçüme gauss gürültüsü eklenir (sensör hatası).
  * NPK/EC/pH:         bitki alımıyla azalan NPK, gübreleme ile artış, EC gübre/buharlaşma ile
                       artar ve sulama (yıkanma) ile düşer, pH yavaş sürüklenir.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Iterator, Optional

# 1 mm su, ~20 cm kök bölgesinde yaklaşık %0.5 hacimsel nem
MM_TO_PCT = 0.5
# 1 kg/da saf besin ≈ 3.8 mg/kg (ppm) (20 cm, 1.3 g/cm3 hacim ağırlığı)
KG_DA_TO_PPM = 3.8


@dataclass
class SensorConfig:
    field_capacity: float = 38.0      # % tarla kapasitesi (doygunluk üst sınırı)
    wilting_point: float = 8.0        # % solma noktası (alt sınır)
    root_depth_m: float = 0.20        # etkin kök derinliği (m); 0.20 m -> 1 mm = %0.5
    base_loss_per_hour: float = 0.45  # % / saat (20 cm referans kök bölgesinde, E=1, T=20°C)
    infiltration_tau_h: float = 1.5   # sızma zaman sabiti (saat)
    drainage_per_hour: float = 0.25   # FC üstü fazlanın saatlik drenaj oranı
    temp_mean: float = 22.0
    temp_amp: float = 8.0
    moisture_noise: float = 0.30
    nutrient_noise: float = 0.5
    ec_noise: float = 0.02
    ph_noise: float = 0.02
    n_uptake_per_hour: float = 0.05   # ppm/saat * evre katsayısı
    p_uptake_per_hour: float = 0.02
    k_uptake_per_hour: float = 0.08

    def __post_init__(self) -> None:
        if isinstance(self.root_depth_m, bool) or not isinstance(self.root_depth_m, (int, float)):
            raise TypeError(f"root_depth_m sayısal olmalı, gelen: {type(self.root_depth_m).__name__}")
        self.root_depth_m = float(self.root_depth_m)
        if not math.isfinite(self.root_depth_m) or self.root_depth_m <= 0:
            raise ValueError(f"root_depth_m > 0 olmalı (gelen {self.root_depth_m})")


class SoilSensorSimulator:
    def __init__(self, initial_moisture: float = 30.0,
                 npk: tuple = (40.0, 20.0, 150.0), ec: float = 1.2, ph: float = 6.5,
                 start: Optional[datetime] = None, config: Optional[SensorConfig] = None,
                 seed: Optional[int] = None, root_depth_m: Optional[float] = None):
        self.cfg = config or SensorConfig()
        if root_depth_m is not None:
            self.set_root_depth(root_depth_m)
        self.rng = random.Random(seed)
        self.now = start or datetime(2026, 5, 1, 0, 0)
        self.moisture = float(initial_moisture)   # gerçek (gürültüsüz) nem
        self.n, self.p, self.k = (float(x) for x in npk)
        self.ec = float(ec)
        self.ph = float(ph)
        self.pending_mm = 0.0                     # henüz sızmamış sulama suyu
        self.total_irrigation_mm = 0.0
        self.total_drained_pct = 0.0

    def set_root_depth(self, root_depth_m: float) -> None:
        if isinstance(root_depth_m, bool) or not isinstance(root_depth_m, (int, float)):
            raise TypeError(f"root_depth_m sayısal olmalı, gelen: {type(root_depth_m).__name__}")
        val = float(root_depth_m)
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"root_depth_m > 0 olmalı (gelen {val})")
        self.cfg.root_depth_m = val

    # ---- ortam fonksiyonları ----
    @staticmethod
    def _phase(hour: float) -> float:
        return math.sin(2 * math.pi * (hour - 9) / 24)

    def temperature(self, when: Optional[datetime] = None) -> float:
        when = when or self.now
        h = when.hour + when.minute / 60
        return self.cfg.temp_mean + self.cfg.temp_amp * self._phase(h)

    def evaporation_index(self, when: Optional[datetime] = None) -> float:
        when = when or self.now
        h = when.hour + when.minute / 60
        return 0.5 * (1 + self._phase(h))

    # ---- eylemler ----
    def irrigate(self, amount_mm: float) -> None:
        if amount_mm < 0:
            raise ValueError("amount_mm negatif olamaz")
        self.pending_mm += amount_mm
        self.total_irrigation_mm += amount_mm

    def fertilize(self, n_kg_da: float = 0.0, p_kg_da: float = 0.0, k_kg_da: float = 0.0) -> None:
        if min(n_kg_da, p_kg_da, k_kg_da) < 0:
            raise ValueError("gübre miktarı negatif olamaz")
        self.n += n_kg_da * KG_DA_TO_PPM
        self.p += p_kg_da * KG_DA_TO_PPM
        self.k += k_kg_da * KG_DA_TO_PPM
        self.ec += 0.08 * (n_kg_da + p_kg_da + k_kg_da)

    # ---- zaman ilerletme ----
    def step(self, minutes: float = 15.0, uptake_factor: float = 1.0) -> Dict[str, float]:
        c = self.cfg
        dt = minutes / 60.0
        temp = self.temperature()
        evap = self.evaporation_index()
        if c.root_depth_m <= 0:
            raise ValueError("root_depth_m > 0 olmalı")
        pct_per_mm = 1.0 / (10.0 * c.root_depth_m)

        # buharlaşma / transpirasyon kaybı (20 cm referansından etkin kök derinliğine ölçeklenir)
        loss_mm = (c.base_loss_per_hour / MM_TO_PCT) * (0.1 + 0.9 * evap) * max(0.2, 1 + 0.04 * (temp - 20)) * dt
        loss = loss_mm * pct_per_mm
        # kayıp kuru toprakta azalır
        dryness = max(0.0, min(1.0, (self.moisture - c.wilting_point) / (c.field_capacity - c.wilting_point)))
        self.moisture -= loss * (0.4 + 0.6 * dryness)

        # kademeli sızma
        if self.pending_mm > 0:
            infil_mm = self.pending_mm * (1 - math.exp(-dt / c.infiltration_tau_h))
            self.pending_mm -= infil_mm
            self.moisture += infil_mm * pct_per_mm
            # yıkanma: sızan su EC'yi düşürür
            self.ec = max(0.2, self.ec - 0.01 * infil_mm)

        # drenaj (tarla kapasitesi üstü)
        if self.moisture > c.field_capacity:
            excess = self.moisture - c.field_capacity
            drained = excess * (1 - math.exp(-c.drainage_per_hour * dt * 4))
            self.moisture -= drained
            self.total_drained_pct += drained
            # drenajla azot yıkanması
            self.n = max(0.0, self.n - drained * 0.5)

        self.moisture = max(c.wilting_point * 0.5, min(self.moisture, 100.0))

        # besin alımı, EC ve pH
        self.n = max(0.0, self.n - c.n_uptake_per_hour * uptake_factor * dt)
        self.p = max(0.0, self.p - c.p_uptake_per_hour * uptake_factor * dt)
        self.k = max(0.0, self.k - c.k_uptake_per_hour * uptake_factor * dt)
        self.ec += 0.004 * loss  # buharlaşma tuzu konsantre eder
        self.ph += self.rng.gauss(0, 0.002)
        self.ph = max(4.5, min(8.5, self.ph))

        self.now += timedelta(minutes=minutes)
        return self.read()

    def read(self) -> Dict[str, float]:
        """Gürültülü sensör okuması."""
        c, g = self.cfg, self.rng.gauss
        return {
            "timestamp": self.now,
            "moisture": round(max(0.0, min(100.0, self.moisture + g(0, c.moisture_noise))), 2),
            "n": round(max(0.0, self.n + g(0, c.nutrient_noise)), 2),
            "p": round(max(0.0, self.p + g(0, c.nutrient_noise)), 2),
            "k": round(max(0.0, self.k + g(0, c.nutrient_noise * 3)), 2),
            "ec": round(max(0.0, self.ec + g(0, c.ec_noise)), 3),
            "ph": round(self.ph + g(0, c.ph_noise), 2),
            "temp": round(self.temperature() + g(0, 0.3), 1),
        }

    def run(self, hours: float, minutes_per_step: float = 15.0) -> Iterator[Dict[str, float]]:
        for _ in range(int(hours * 60 / minutes_per_step)):
            yield self.step(minutes_per_step)


if __name__ == "__main__":
    sim = SoilSensorSimulator(initial_moisture=32, seed=1)
    for r in sim.run(24, 120):
        print(r["timestamp"].strftime("%H:%M"), r["moisture"], r["temp"])
    sim.irrigate(20)
    for r in sim.run(6, 60):
        print("sulama sonrası", r["timestamp"].strftime("%H:%M"), r["moisture"])
