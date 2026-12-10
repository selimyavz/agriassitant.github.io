"""Ürün (domates, buğday) fenolojik evre ve su/besin parametreleri.

Değerler MVP için FAO-56 ve genel zirai literatürden yaklaşık alınmıştır;
gerçek uygulamada bölgesel ölçümlerle kalibre edilmelidir.
- kc: bitki katsayısı (ETc = Kc * ET0)
- moisture_min/max: hedef hacimsel toprak nemi (%)
- npk_kg_da: evre başına önerilen saf N-P2O5-K2O (kg/da)
- ec_max: tolere edilen toprak EC (dS/m), ph_range: ideal pH aralığı
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

STAGE_ORDER = ["ekim", "gelisim", "ciceklenme", "hasat"]


@dataclass(frozen=True)
class Stage:
    key: str                      # ekim | gelisim | ciceklenme | hasat
    name: str                     # görüntü adı
    duration_days: int
    kc: float
    moisture_min: float
    moisture_max: float
    npk_kg_da: Tuple[float, float, float]
    notes: str = ""


@dataclass(frozen=True)
class Crop:
    key: str
    name: str
    stages: Tuple[Stage, ...]
    ec_max: float
    ph_range: Tuple[float, float]
    critical_moisture: float      # altında bitki stresi (%)
    npk_optimal_ppm: Tuple[float, float, float] = (40.0, 20.0, 150.0)  # N, P, K toprak hedef (mg/kg)

    @property
    def total_days(self) -> int:
        return sum(s.duration_days for s in self.stages)

    def stage(self, key: str) -> Stage:
        for s in self.stages:
            if s.key == key:
                return s
        raise KeyError(f"{self.key} için '{key}' evresi yok. Geçerli: {[s.key for s in self.stages]}")

    def stage_for_day(self, day: int) -> Stage:
        """Ekimden itibaren gün sayısına göre evreyi döndürür (aşımda 'hasat')."""
        if day < 0:
            raise ValueError("day >= 0 olmalı")
        acc = 0
        for s in self.stages:
            acc += s.duration_days
            if day < acc:
                return s
        return self.stages[-1]

    def to_dict(self) -> dict:
        return asdict(self)


CROPS: Dict[str, Crop] = {
    "domates": Crop(
        key="domates", name="Domates", ec_max=2.5, ph_range=(6.0, 6.8), critical_moisture=22.0,
        npk_optimal_ppm=(45.0, 25.0, 180.0),
        stages=(
            Stage("ekim", "Ekim / Fide dikimi", 25, 0.60, 28, 38, (2.0, 3.0, 2.0),
                  "Fide dikiminde kök bölgesi nemli tutulmalı; hafif ve sık sulama."),
            Stage("gelisim", "Vejetatif gelişim", 35, 0.85, 26, 36, (4.0, 2.0, 4.0),
                  "Azot ağırlıklı gübreleme; kök derinliği artar."),
            Stage("ciceklenme", "Çiçeklenme / Meyve tutumu", 40, 1.15, 30, 40, (3.0, 3.0, 8.0),
                  "Potasyum ihtiyacı artar; nem dalgalanması çiçek dökümü ve çatlamaya yol açar."),
            Stage("hasat", "Olgunlaşma / Hasat", 30, 0.80, 24, 32, (0.0, 0.0, 3.0),
                  "Sulama azaltılır; azot kesilir, meyve kalitesi için potasyum."),
        ),
    ),
    "bugday": Crop(
        key="bugday", name="Buğday", ec_max=6.0, ph_range=(6.0, 7.5), critical_moisture=15.0,
        npk_optimal_ppm=(35.0, 15.0, 120.0),
        stages=(
            Stage("ekim", "Ekim / Çimlenme-çıkış", 20, 0.35, 22, 32, (3.0, 6.0, 3.0),
                  "Çıkış için yeterli nem; taban gübresi (DAP) ekimle verilir."),
            Stage("gelisim", "Kardeşlenme / Sapa kalkma", 120, 0.80, 18, 30, (8.0, 0.0, 0.0),
                  "Üst gübre azotu kardeşlenme ve sapa kalkma başında bölünerek verilir."),
            Stage("ciceklenme", "Başaklanma / Çiçeklenme / Dane dolumu", 40, 1.15, 20, 32, (3.0, 0.0, 0.0),
                  "En hassas dönem; su stresi verimi doğrudan düşürür."),
            Stage("hasat", "Olgunlaşma / Hasat", 25, 0.25, 10, 20, (0.0, 0.0, 0.0),
                  "Sulama kesilir; hasat dane nemi %12-14 iken yapılır."),
        ),
    ),
}

_ALIASES = {"tomato": "domates", "wheat": "bugday", "buğday": "bugday"}


def normalize_crop_key(name: str) -> str:
    k = name.strip().lower()
    return _ALIASES.get(k, k)


def get_crop(name: str) -> Crop:
    k = normalize_crop_key(name)
    if k not in CROPS:
        raise KeyError(f"Desteklenmeyen ürün: '{name}'. Desteklenenler: {list(CROPS)}")
    return CROPS[k]


def list_crops() -> List[str]:
    return list(CROPS)


def export_json(path: Optional[str] = None) -> str:
    """Tüm ürün verisini JSON'a döker; path verilirse dosyaya yazar."""
    text = json.dumps({k: c.to_dict() for k, c in CROPS.items()}, ensure_ascii=False, indent=2)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return text
