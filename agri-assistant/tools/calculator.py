"""Deterministik agronomi hesaplayıcısı (FAO-56 / CROPWAT mantığı).

Bu modül LLM'den bağımsızdır: aynı girdi her zaman aynı çıktıyı verir. Agent (FAZ 3)
sayısal kararları tahmin etmek yerine bu fonksiyonları "araç" olarak çağırır.

İçerik
------
* Meteoroloji yardımcıları: doymuş buhar basıncı, psikrometrik sabit, Ra, gün uzunluğu
* ET0: FAO-56 Penman-Monteith (eşitlik 6) ve Hargreaves (eşitlik 52)
* ETc = Kc * ET0, su stresi katsayısı Ks (eşitlik 84)
* Kök bölgesi: TAW (eş. 82), RAW (eş. 83), sensör neminden tükenme (Dr)
* Efektif yağış (sabit oran / USDA-SCS, CROPWAT seçenekleri)
* Günlük kök bölgesi su dengesi (eş. 85) ve sulama önerisi (net/brüt, m³/da)
* Gübre dozajı: evre ihtiyacı + toprak analizi + EC/pH düzeltmesi -> ticari gübre (kg/da)

Birimler: sıcaklık °C, rüzgar m/s (2 m), radyasyon MJ/m²/gün, su mm, nem % (hacimsel),
toprak besini mg/kg (ppm), gübre kg/da. 1 mm su 1 dekarda (1000 m²) = 1 m³.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from data.crops import Crop, Stage, get_crop

# ----------------------------------------------------------------------------
# Sabitler
# ----------------------------------------------------------------------------
SOLAR_CONSTANT = 0.0820          # Gsc, MJ/m²/dk
STEFAN_BOLTZMANN = 4.903e-9      # MJ/K⁴/m²/gün
ALBEDO = 0.23                    # referans çim

# Kök derinliği (m) evrelere göre ve tükenme oranı p (FAO-56 Tablo 22 temelli, MVP değerleri)
ROOT_DEPTH_M: Dict[str, Dict[str, float]] = {
    "domates": {"ekim": 0.25, "gelisim": 0.50, "ciceklenme": 0.70, "hasat": 0.70},
    "bugday": {"ekim": 0.30, "gelisim": 0.80, "ciceklenme": 1.20, "hasat": 1.20},
}
DEPLETION_P: Dict[str, float] = {"domates": 0.40, "bugday": 0.55}

# Ticari gübreler: (N, P2O5, K2O) oranları
FERTILIZERS: Dict[str, Tuple[float, float, float]] = {
    "DAP (18-46-0)": (0.18, 0.46, 0.0),
    "Üre (46-0-0)": (0.46, 0.0, 0.0),
    "Amonyum Sülfat (21-0-0)": (0.21, 0.0, 0.0),
    "Potasyum Sülfat (0-0-50)": (0.0, 0.0, 0.50),
}


# ----------------------------------------------------------------------------
# Tip güvenliği yardımcıları
# ----------------------------------------------------------------------------
def _num(name: str, value: object, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    """Sayısal değeri doğrular: bool/str/None reddedilir, NaN/inf reddedilir, aralık kontrol edilir."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"'{name}' sayısal olmalı, gelen: {type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"'{name}' sonlu bir sayı olmalı")
    if lo is not None and v < lo:
        raise ValueError(f"'{name}' >= {lo} olmalı (gelen {v})")
    if hi is not None and v > hi:
        raise ValueError(f"'{name}' <= {hi} olmalı (gelen {v})")
    return v


def _crop_stage(crop: str | Crop, stage: str) -> Tuple[Crop, Stage]:
    c = crop if isinstance(crop, Crop) else get_crop(crop)
    return c, c.stage(stage)


# ----------------------------------------------------------------------------
# Meteoroloji yardımcıları (FAO-56 Bölüm 3)
# ----------------------------------------------------------------------------
def saturation_vapour_pressure(t_c: float) -> float:
    """e°(T), kPa (eş. 11)."""
    t = _num("t_c", t_c, -60, 70)
    return 0.6108 * math.exp(17.27 * t / (t + 237.3))


def slope_vapour_pressure_curve(t_c: float) -> float:
    """Δ, kPa/°C (eş. 13)."""
    t = _num("t_c", t_c, -60, 70)
    return 4098 * saturation_vapour_pressure(t) / (t + 237.3) ** 2


def psychrometric_constant(elevation_m: float) -> float:
    """γ, kPa/°C (eş. 7-8)."""
    z = _num("elevation_m", elevation_m, -500, 9000)
    pressure = 101.3 * ((293 - 0.0065 * z) / 293) ** 5.26
    return 0.000665 * pressure


def wind_speed_2m(wind_ms: float, height_m: float = 10.0) -> float:
    """Ölçüm yüksekliğindeki rüzgarı 2 m'ye dönüştürür (eş. 47)."""
    u = _num("wind_ms", wind_ms, 0, 75)
    z = _num("height_m", height_m, 0.5, 100)
    return u * 4.87 / math.log(67.8 * z - 5.42)


def _sunset_angle(lat_rad: float, decl: float) -> float:
    x = -math.tan(lat_rad) * math.tan(decl)
    return math.acos(max(-1.0, min(1.0, x)))


def extraterrestrial_radiation(latitude_deg: float, day_of_year: int) -> float:
    """Ra, MJ/m²/gün (eş. 21)."""
    lat = math.radians(_num("latitude_deg", latitude_deg, -90, 90))
    j = int(_num("day_of_year", day_of_year, 1, 366))
    dr = 1 + 0.033 * math.cos(2 * math.pi * j / 365)
    decl = 0.409 * math.sin(2 * math.pi * j / 365 - 1.39)
    ws = _sunset_angle(lat, decl)
    return (24 * 60 / math.pi) * SOLAR_CONSTANT * dr * (
        ws * math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.sin(ws))


def daylight_hours(latitude_deg: float, day_of_year: int) -> float:
    """N, saat (eş. 34)."""
    lat = math.radians(_num("latitude_deg", latitude_deg, -90, 90))
    j = int(_num("day_of_year", day_of_year, 1, 366))
    decl = 0.409 * math.sin(2 * math.pi * j / 365 - 1.39)
    return 24 / math.pi * _sunset_angle(lat, decl)


# ----------------------------------------------------------------------------
# ET0
# ----------------------------------------------------------------------------
def et0_hargreaves(t_min: float, t_max: float, latitude_deg: float, day_of_year: int) -> float:
    """Hargreaves ET0 (mm/gün, eş. 52) - yalnızca sıcaklık verisi varsa."""
    tmin, tmax = _num("t_min", t_min, -60, 60), _num("t_max", t_max, -60, 70)
    if tmax < tmin:
        raise ValueError("t_max, t_min'den küçük olamaz")
    ra = extraterrestrial_radiation(latitude_deg, day_of_year)
    tmean = (tmax + tmin) / 2
    return max(0.0, 0.0023 * (tmean + 17.8) * math.sqrt(tmax - tmin) * 0.408 * ra)


def et0_penman_monteith(t_min: float, t_max: float, wind_2m: float, latitude_deg: float,
                        day_of_year: int, elevation_m: float = 0.0, *,
                        rh_min: Optional[float] = None, rh_max: Optional[float] = None,
                        rh_mean: Optional[float] = None, solar_radiation: Optional[float] = None,
                        sunshine_hours: Optional[float] = None, krs: float = 0.16) -> float:
    """FAO-56 Penman-Monteith günlük referans ET0 (mm/gün, eş. 6).

    Nem: (rh_min ve rh_max) veya rh_mean verilmelidir.
    Radyasyon: solar_radiation (Rs) > sunshine_hours (Angstrom) > Hargreaves Rs tahmini.
    Toprak ısı akısı G günlük adımda 0 kabul edilir.
    """
    tmin, tmax = _num("t_min", t_min, -60, 60), _num("t_max", t_max, -60, 70)
    if tmax < tmin:
        raise ValueError("t_max, t_min'den küçük olamaz")
    u2 = _num("wind_2m", wind_2m, 0, 50)
    z = _num("elevation_m", elevation_m, -500, 9000)
    tmean = (tmax + tmin) / 2

    es = (saturation_vapour_pressure(tmax) + saturation_vapour_pressure(tmin)) / 2
    if rh_min is not None and rh_max is not None:
        ea = (saturation_vapour_pressure(tmin) * _num("rh_max", rh_max, 0, 100) / 100
              + saturation_vapour_pressure(tmax) * _num("rh_min", rh_min, 0, 100) / 100) / 2
    elif rh_mean is not None:
        ea = _num("rh_mean", rh_mean, 0, 100) / 100 * es
    else:
        raise ValueError("rh_min+rh_max veya rh_mean verilmelidir")

    ra = extraterrestrial_radiation(latitude_deg, day_of_year)
    if solar_radiation is not None:
        rs = _num("solar_radiation", solar_radiation, 0, 50)
    elif sunshine_hours is not None:
        n_max = daylight_hours(latitude_deg, day_of_year)
        n = _num("sunshine_hours", sunshine_hours, 0, 24)
        rs = (0.25 + 0.50 * min(n, n_max) / n_max) * ra if n_max > 0 else 0.0
    else:
        rs = _num("krs", krs, 0.1, 0.25) * math.sqrt(tmax - tmin) * ra

    rso = (0.75 + 2e-5 * z) * ra
    rns = (1 - ALBEDO) * rs
    rel_rs = min(rs / rso, 1.0) if rso > 0 else 0.0
    rnl = (STEFAN_BOLTZMANN * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
           * (0.34 - 0.14 * math.sqrt(max(ea, 0.0))) * (1.35 * rel_rs - 0.35))
    rn = rns - rnl
    g = 0.0

    delta = slope_vapour_pressure_curve(tmean)
    gamma = psychrometric_constant(z)
    num = 0.408 * delta * (rn - g) + gamma * 900 / (tmean + 273) * u2 * (es - ea)
    den = delta + gamma * (1 + 0.34 * u2)
    return max(0.0, num / den)


# ----------------------------------------------------------------------------
# ETc, toprak suyu
# ----------------------------------------------------------------------------
def crop_et(et0: float, crop: str | Crop, stage: str, ks: float = 1.0) -> float:
    """ETc (ks<1 ise ETc,adj) = Ks * Kc * ET0, mm/gün."""
    _, s = _crop_stage(crop, stage)
    return _num("ks", ks, 0, 1) * s.kc * _num("et0", et0, 0, 30)


@dataclass(frozen=True)
class SoilProperties:
    """Hacimsel nem değerleri % cinsinden (FAZ 1 sensör çıktısıyla uyumlu)."""
    field_capacity_pct: float = 38.0
    wilting_point_pct: float = 8.0

    def __post_init__(self) -> None:
        fc = _num("field_capacity_pct", self.field_capacity_pct, 1, 70)
        wp = _num("wilting_point_pct", self.wilting_point_pct, 0, 60)
        if wp >= fc:
            raise ValueError("Solma noktası tarla kapasitesinden küçük olmalı")


def root_depth(crop: str | Crop, stage: str) -> float:
    c, s = _crop_stage(crop, stage)
    return ROOT_DEPTH_M[c.key][s.key]


def total_available_water(soil: SoilProperties, root_depth_m: float) -> float:
    """TAW = 1000 (θFC - θWP) Zr, mm (eş. 82)."""
    zr = _num("root_depth_m", root_depth_m, 0.05, 5)
    return 10 * (soil.field_capacity_pct - soil.wilting_point_pct) * zr


def readily_available_water(taw: float, p: float) -> float:
    """RAW = p * TAW, mm (eş. 83)."""
    return _num("p", p, 0.05, 0.95) * _num("taw", taw, 0)


def depletion_from_moisture(moisture_pct: float, soil: SoilProperties, root_depth_m: float) -> float:
    """Sensör neminden kök bölgesi tükenmesi Dr (mm), [0, TAW] aralığına kırpılır."""
    m = _num("moisture_pct", moisture_pct, 0, 100)
    zr = _num("root_depth_m", root_depth_m, 0.05, 5)
    taw = total_available_water(soil, zr)
    return max(0.0, min(taw, 10 * (soil.field_capacity_pct - m) * zr))


def water_stress_coefficient(depletion_mm: float, taw: float, raw: float) -> float:
    """Ks (eş. 84): Dr <= RAW ise 1, aksi halde doğrusal azalır."""
    dr, taw, raw = _num("depletion_mm", depletion_mm, 0), _num("taw", taw, 0), _num("raw", raw, 0)
    if dr <= raw:
        return 1.0
    if taw <= raw:
        return 0.0
    return max(0.0, min(1.0, (taw - dr) / (taw - raw)))


def effective_rainfall(rain_mm: float, method: Literal["fixed", "usda_scs"] = "fixed",
                       fraction: float = 0.8) -> float:
    """Efektif yağış (CROPWAT seçenekleri).

    * fixed: Peff = fraction * P (günlük kullanımda varsayılan)
    * usda_scs: aylık toplam yağış için USDA-SCS formülü
    """
    p = _num("rain_mm", rain_mm, 0, 2000)
    if method == "fixed":
        return _num("fraction", fraction, 0, 1) * p
    if method == "usda_scs":
        return p * (125 - 0.2 * p) / 125 if p <= 250 else 125 + 0.1 * p
    raise ValueError(f"Bilinmeyen yöntem: {method}")


# ----------------------------------------------------------------------------
# Sulama önerisi
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class IrrigationPlan:
    crop: str
    stage: str
    irrigate: bool
    net_mm: float
    gross_mm: float
    volume_m3_per_da: float
    total_volume_m3: float
    etc_mm: float
    effective_rain_mm: float
    depletion_mm: float              # tahmini (ET ve yağış sonrası) tükenme
    taw_mm: float
    raw_mm: float
    predicted_moisture_pct: float
    target_moisture_pct: float
    reasons: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


def irrigation_requirement(crop: str | Crop, stage: str, moisture_pct: float, et0_mm: float,
                           rain_forecast_mm: float = 0.0, soil: Optional[SoilProperties] = None,
                           efficiency: float = 0.90, area_da: float = 1.0,
                           horizon_days: float = 1.0) -> IrrigationPlan:
    """Sensör nemi + ET0 + yağış tahmininden sulama ihtiyacı.

    Ufuk (horizon_days) sonunda beklenen nem hesaplanır; tükenme RAW'ı aşarsa veya nem
    evrenin alt sınırının altına düşerse, nem evre üst sınırına (≤ FC) tamamlanır.
    efficiency: sistem randımanı (damla ~0.90, yağmurlama ~0.75, salma ~0.60).
    """
    soil = soil or SoilProperties()
    c, s = _crop_stage(crop, stage)
    m = _num("moisture_pct", moisture_pct, 0, 100)
    et0 = _num("et0_mm", et0_mm, 0, 30)
    eff = _num("efficiency", efficiency, 0.3, 1.0)
    area = _num("area_da", area_da, 0)
    days = _num("horizon_days", horizon_days, 0.1, 15)

    zr = ROOT_DEPTH_M[c.key][s.key]
    taw = total_available_water(soil, zr)
    raw = readily_available_water(taw, DEPLETION_P[c.key])
    etc = s.kc * et0 * days
    peff = effective_rainfall(rain_forecast_mm)

    mm_per_pct = 10 * zr
    predicted = max(soil.wilting_point_pct, min(soil.field_capacity_pct, m - (etc - peff) / mm_per_pct))
    dr = 10 * (soil.field_capacity_pct - predicted) * zr
    target = min(soil.field_capacity_pct, s.moisture_max)

    reasons: List[str] = []
    trigger = False
    if dr >= raw:
        trigger = True
        reasons.append(f"Tahmini tükenme {dr:.1f} mm ≥ RAW {raw:.1f} mm (stres eşiği).")
    if predicted < s.moisture_min:
        trigger = True
        reasons.append(f"Tahmini nem %{predicted:.1f} < evre alt sınırı %{s.moisture_min:.0f}.")
    if peff > 0:
        reasons.append(f"Beklenen efektif yağış {peff:.1f} mm hesaba katıldı.")

    net = max(0.0, (target - predicted) * mm_per_pct) if trigger else 0.0
    if trigger and net == 0.0:
        trigger = False
        reasons.append("Hedef nem zaten sağlanıyor; sulama gerekmiyor.")
    if not trigger and not reasons:
        reasons.append(f"Nem yeterli (tahmini %{predicted:.1f}, tükenme {dr:.1f} mm < RAW {raw:.1f} mm).")
    gross = net / eff

    return IrrigationPlan(
        crop=c.key, stage=s.key, irrigate=trigger, net_mm=round(net, 2), gross_mm=round(gross, 2),
        volume_m3_per_da=round(gross, 2), total_volume_m3=round(gross * area, 2),
        etc_mm=round(etc, 2), effective_rain_mm=round(peff, 2), depletion_mm=round(dr, 2),
        taw_mm=round(taw, 2), raw_mm=round(raw, 2), predicted_moisture_pct=round(predicted, 2),
        target_moisture_pct=round(target, 2), reasons=tuple(reasons),
    )


# ----------------------------------------------------------------------------
# Günlük su dengesi simülasyonu (eş. 85)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DailyClimate:
    et0_mm: float
    rain_mm: float = 0.0

    def __post_init__(self) -> None:
        _num("et0_mm", self.et0_mm, 0, 30)
        _num("rain_mm", self.rain_mm, 0, 1000)


@dataclass(frozen=True)
class DayBalance:
    day: int
    depletion_start_mm: float
    etc_adj_mm: float
    ks: float
    effective_rain_mm: float
    irrigation_mm: float           # net
    deep_percolation_mm: float
    depletion_end_mm: float


def simulate_water_balance(crop: str | Crop, stage: str, climate: Sequence[DailyClimate],
                           initial_depletion_mm: float = 0.0, soil: Optional[SoilProperties] = None,
                           auto_irrigate: bool = True, refill_fraction: float = 1.0) -> List[DayBalance]:
    """Dr,i = Dr,i-1 - Peff - I + ETc,adj + DP (yüzey akış ve kapiler yükselme ihmal).

    auto_irrigate: gün başında Dr > RAW ise tükenmenin refill_fraction kadarı sulanır.
    """
    soil = soil or SoilProperties()
    c, s = _crop_stage(crop, stage)
    taw = total_available_water(soil, ROOT_DEPTH_M[c.key][s.key])
    raw = readily_available_water(taw, DEPLETION_P[c.key])
    dr = _num("initial_depletion_mm", initial_depletion_mm, 0, taw)
    refill = _num("refill_fraction", refill_fraction, 0, 1)

    out: List[DayBalance] = []
    for i, day in enumerate(climate):
        start = dr
        irr = refill * dr if (auto_irrigate and dr > raw) else 0.0
        ks = water_stress_coefficient(dr - irr, taw, raw)   # sulama gün başında yapılır
        etc = ks * s.kc * day.et0_mm
        peff = effective_rainfall(day.rain_mm)
        dr_new = dr - peff - irr + etc
        dp = max(0.0, -dr_new)          # FC üstü su drenaja gider
        dr = max(0.0, min(taw, dr_new))
        out.append(DayBalance(i, round(start, 3), round(etc, 3), round(ks, 3), round(peff, 3),
                              round(irr, 3), round(dp, 3), round(dr, 3)))
    return out


# ----------------------------------------------------------------------------
# Gübre dozajı
# ----------------------------------------------------------------------------
# Toprak besini / optimal oranına göre doz çarpanı (parçalı doğrusal)
_SUFFICIENCY_CURVE: Tuple[Tuple[float, float], ...] = ((0.0, 1.5), (0.5, 1.25), (1.0, 1.0), (1.5, 0.5), (2.0, 0.0))


def sufficiency_factor(soil_ppm: float, optimal_ppm: float) -> float:
    """Toprak analizi düşükse dozu artırır (≤1.5x), yüksekse azaltır (≥2x optimalde 0)."""
    opt = _num("optimal_ppm", optimal_ppm, 1e-6)
    ratio = _num("soil_ppm", soil_ppm, 0) / opt
    pts = _SUFFICIENCY_CURVE
    if ratio >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= ratio <= x1:
            return y0 + (y1 - y0) * (ratio - x0) / (x1 - x0)
    return pts[0][1]


@dataclass(frozen=True)
class FertilizerPlan:
    crop: str
    stage: str
    nutrients_kg_da: Dict[str, float]         # N, P2O5, K2O (saf besin)
    products_kg_da: Dict[str, float]          # ticari gübre
    products_total_kg: Dict[str, float]       # alan için toplam
    per_application_kg_da: Dict[str, float]   # bölünmüş uygulama başına
    splits: int
    factors: Dict[str, float]
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


def nitrogen_source_for_ph(crop: str | Crop, ph: float) -> str:
    """Ürün ideal pH üst sınırına göre azot kaynağı seçer (yüksek pH'ta Amonyum Sülfat)."""
    c = crop if isinstance(crop, Crop) else get_crop(crop)
    ph_v = _num("ph", ph, 0, 14)
    return "Amonyum Sülfat (21-0-0)" if ph_v > c.ph_range[1] else "Üre (46-0-0)"


def fertilizer_plan(crop: str | Crop, stage: str, soil_n_ppm: float, soil_p_ppm: float,
                    soil_k_ppm: float, ec_ds_m: float, ph: float, area_da: float = 1.0,
                    splits: int = 1) -> FertilizerPlan:
    """Evre NPK ihtiyacını toprak analizi, EC ve pH'a göre düzeltip ticari gübreye çevirir.

    Sıra: P2O5 -> DAP (içerdiği N düşülür), K2O -> Potasyum Sülfat, kalan N -> Üre
    (pH ürün ideal üst sınırını aşıyorsa asitleştirici etkisi için Amonyum Sülfat).
    """
    c, s = _crop_stage(crop, stage)
    n_ppm, p_ppm, k_ppm = (_num("soil_n_ppm", soil_n_ppm, 0, 5000), _num("soil_p_ppm", soil_p_ppm, 0, 5000),
                           _num("soil_k_ppm", soil_k_ppm, 0, 10000))
    ec = _num("ec_ds_m", ec_ds_m, 0, 50)
    ph_v = _num("ph", ph, 0, 14)
    area = _num("area_da", area_da, 0)
    if isinstance(splits, bool) or not isinstance(splits, int) or splits < 1:
        raise ValueError("splits pozitif tam sayı olmalı")

    base_n, base_p, base_k = s.npk_kg_da
    opt_n, opt_p, opt_k = c.npk_optimal_ppm
    f = {"N": sufficiency_factor(n_ppm, opt_n), "P2O5": sufficiency_factor(p_ppm, opt_p),
         "K2O": sufficiency_factor(k_ppm, opt_k), "EC": 1.0}
    warnings: List[str] = []

    if ec >= c.ec_max:
        f["EC"] = 0.0
        warnings.append(f"Toprak EC {ec:.2f} dS/m ≥ sınır {c.ec_max} dS/m: gübreleme durduruldu, "
                        "yıkama sulaması önerilir.")
    elif ec >= 0.8 * c.ec_max:
        f["EC"] = 0.5
        warnings.append(f"Toprak EC {ec:.2f} dS/m sınıra yakın: doz %50 azaltıldı.")

    n_need = base_n * f["N"] * f["EC"]
    p_need = base_p * f["P2O5"] * f["EC"]
    k_need = base_k * f["K2O"] * f["EC"]

    products: Dict[str, float] = {}
    n_supplied = 0.0
    if p_need > 0:
        dap = p_need / FERTILIZERS["DAP (18-46-0)"][1]
        products["DAP (18-46-0)"] = dap
        n_supplied = dap * FERTILIZERS["DAP (18-46-0)"][0]
    if k_need > 0:
        products["Potasyum Sülfat (0-0-50)"] = k_need / FERTILIZERS["Potasyum Sülfat (0-0-50)"][2]
    n_rest = n_need - n_supplied
    selected_n_source: Optional[str] = None
    if n_rest > 0:
        selected_n_source = nitrogen_source_for_ph(c, ph_v)
        products[selected_n_source] = n_rest / FERTILIZERS[selected_n_source][0]
    elif n_supplied > n_need + 0.5:
        warnings.append(f"DAP ile {n_supplied - n_need:.1f} kg/da fazladan N veriliyor.")

    lo, hi = c.ph_range
    if ph_v < lo:
        warnings.append(f"pH {ph_v:.2f} ideal aralığın ({lo}-{hi}) altında: kireçleme değerlendirilmeli, "
                        "fosfor yarayışlılığı düşebilir.")
    elif ph_v > hi:
        if selected_n_source == "Amonyum Sülfat (21-0-0)":
            warnings.append(f"pH {ph_v:.2f} ideal aralığın ({lo}-{hi}) üstünde: asidik karakterli azot kaynağı "
                            "seçildi, mikro element eksikliği izlenmeli.")
        else:
            warnings.append(f"pH {ph_v:.2f} ideal aralığın ({lo}-{hi}) üstünde: yüksek pH nedeniyle mikro "
                            "element eksikliği izlenmeli.")

    products = {k: round(v, 2) for k, v in products.items() if v > 0}
    nutrients = {"N": round(max(n_need, n_supplied), 2), "P2O5": round(p_need, 2), "K2O": round(k_need, 2)}
    return FertilizerPlan(
        crop=c.key, stage=s.key, nutrients_kg_da=nutrients, products_kg_da=products,
        products_total_kg={k: round(v * area, 2) for k, v in products.items()},
        per_application_kg_da={k: round(v / splits, 2) for k, v in products.items()},
        splits=splits, factors={k: round(v, 3) for k, v in f.items()}, warnings=tuple(warnings),
    )
