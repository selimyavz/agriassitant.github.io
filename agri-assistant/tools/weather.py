"""Hava durumu araçları.

* OpenWeatherProvider: OpenWeather API (anahtar yoksa `available` False).
* MockWeatherProvider: deterministik, güvenli fallback.
* MGMProvider: MGM (Meteoroloji Genel Müdürlüğü) için genişletilebilir iskelet.
* WeatherService: sağlayıcıları sırayla dener, hata olursa mock'a düşer.

Yeni kaynak eklemek için `WeatherProvider`'ı miras alıp `get_current` ve `get_forecast`
yazmak yeterlidir.
"""
from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Sequence

try:
    import requests
except ImportError:  # requests kurulu değilse mock yine çalışsın
    requests = None  # type: ignore

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class WeatherError(Exception):
    pass


@dataclass
class WeatherData:
    temp_c: float
    humidity: float            # %
    wind_ms: float
    rain_mm: float             # son/ilgili periyot yağışı
    source: str                # openweather | mock | mgm
    timestamp: datetime = field(default_factory=datetime.now)
    temp_min_c: Optional[float] = None
    temp_max_c: Optional[float] = None
    description: str = ""
    is_fallback: bool = False

    def et0_estimate(self) -> float:
        """Basit günlük ET0 tahmini (mm/gün), Hargreaves benzeri.
        Min/max yoksa temp ± 5 kullanılır. Yaklaşık değerdir."""
        tmax = self.temp_max_c if self.temp_max_c is not None else self.temp_c + 5
        tmin = self.temp_min_c if self.temp_min_c is not None else self.temp_c - 5
        ra = 15.0  # MJ/m2/gün ~ orta enlem yaz için sabit yaklaşım
        et0 = 0.0023 * (self.temp_c + 17.8) * math.sqrt(max(tmax - tmin, 0.0)) * ra * 0.408
        # rüzgar ve nem düzeltmesi
        et0 *= (1 + 0.03 * self.wind_ms) * (1.2 - self.humidity / 250)
        return round(max(0.0, et0), 2)


class WeatherProvider(ABC):
    name = "base"

    @property
    def available(self) -> bool:
        return True

    @abstractmethod
    def get_current(self, lat: float, lon: float) -> WeatherData: ...

    @abstractmethod
    def get_forecast(self, lat: float, lon: float, hours: int = 24) -> List[WeatherData]: ...


class OpenWeatherProvider(WeatherProvider):
    name = "openweather"
    BASE = "https://api.openweathermap.org/data/2.5"

    def __init__(self, api_key: Optional[str] = None, timeout: float = 8.0, session=None):
        self.api_key = api_key if api_key is not None else os.getenv("OPENWEATHER_API_KEY", "")
        self.timeout = timeout
        self.session = session or (requests.Session() if requests else None)

    @property
    def available(self) -> bool:
        return bool(self.api_key) and self.session is not None

    def _get(self, endpoint: str, lat: float, lon: float) -> dict:
        if not self.available:
            raise WeatherError("OpenWeather API anahtarı yok veya requests kurulu değil")
        try:
            r = self.session.get(f"{self.BASE}/{endpoint}", timeout=self.timeout,
                                 params={"lat": lat, "lon": lon, "appid": self.api_key,
                                         "units": "metric", "lang": "tr"})
            r.raise_for_status()
            return r.json()
        except Exception as e:  # ağ, HTTP, JSON hataları
            raise WeatherError(f"OpenWeather isteği başarısız: {e}") from e

    @staticmethod
    def _parse(item: dict, ts: Optional[datetime] = None) -> WeatherData:
        try:
            main = item["main"]
            rain = item.get("rain", {})
            return WeatherData(
                temp_c=float(main["temp"]), humidity=float(main["humidity"]),
                wind_ms=float(item.get("wind", {}).get("speed", 0.0)),
                rain_mm=float(rain.get("1h", rain.get("3h", 0.0))),
                temp_min_c=main.get("temp_min"), temp_max_c=main.get("temp_max"),
                description=(item.get("weather") or [{}])[0].get("description", ""),
                source="openweather",
                timestamp=ts or datetime.fromtimestamp(item.get("dt", datetime.now().timestamp())),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise WeatherError(f"OpenWeather yanıtı çözümlenemedi: {e}") from e

    def get_current(self, lat: float, lon: float) -> WeatherData:
        return self._parse(self._get("weather", lat, lon))

    def get_forecast(self, lat: float, lon: float, hours: int = 24) -> List[WeatherData]:
        data = self._get("forecast", lat, lon)  # 3 saatlik adımlar
        steps = max(1, hours // 3)
        return [self._parse(i) for i in data.get("list", [])[:steps]]


class MockWeatherProvider(WeatherProvider):
    """Deterministik sahte veri: günlük sinüs sıcaklık, sabit nem/rüzgar, yağış yok."""
    name = "mock"

    def __init__(self, base_temp: float = 22.0, amp: float = 8.0, humidity: float = 55.0,
                 wind: float = 2.5, rain_mm: float = 0.0):
        self.base_temp, self.amp, self.humidity, self.wind, self.rain = base_temp, amp, humidity, wind, rain_mm

    def _at(self, when: datetime, fallback: bool = False) -> WeatherData:
        h = when.hour + when.minute / 60
        t = self.base_temp + self.amp * math.sin(2 * math.pi * (h - 9) / 24)
        return WeatherData(temp_c=round(t, 1), humidity=self.humidity, wind_ms=self.wind, rain_mm=self.rain,
                           temp_min_c=self.base_temp - self.amp, temp_max_c=self.base_temp + self.amp,
                           source="mock", timestamp=when, description="simüle edilmiş veri",
                           is_fallback=fallback)

    def get_current(self, lat: float = 0, lon: float = 0, when: Optional[datetime] = None) -> WeatherData:
        return self._at(when or datetime.now())

    def get_forecast(self, lat: float = 0, lon: float = 0, hours: int = 24) -> List[WeatherData]:
        from datetime import timedelta
        now = datetime.now()
        return [self._at(now + timedelta(hours=3 * i)) for i in range(max(1, hours // 3))]


class MGMProvider(WeatherProvider):
    """MGM entegrasyonu için iskelet. MGM'nin resmi/kararlı bir genel API'si olmadığından
    veri çekme `_fetch` içinde uygulanmalıdır (ör. kurumsal erişim, il/ilçe istasyon verisi).
    Uygulanana kadar `available` False döner ve servis sonraki sağlayıcıya geçer."""
    name = "mgm"

    def __init__(self, station_id: Optional[str] = None):
        self.station_id = station_id

    @property
    def available(self) -> bool:
        return False  # _fetch uygulanınca True yapın

    def _fetch(self, lat: float, lon: float) -> dict:
        raise NotImplementedError("MGM veri kaynağı henüz uygulanmadı")

    def get_current(self, lat: float, lon: float) -> WeatherData:
        raise WeatherError("MGM sağlayıcısı henüz uygulanmadı")

    def get_forecast(self, lat: float, lon: float, hours: int = 24) -> List[WeatherData]:
        raise WeatherError("MGM sağlayıcısı henüz uygulanmadı")


class WeatherService:
    """Sağlayıcıları sırayla dener; hiçbiri çalışmazsa mock'a düşer (asla exception fırlatmaz)."""

    def __init__(self, providers: Optional[Sequence[WeatherProvider]] = None,
                 fallback: Optional[WeatherProvider] = None):
        self.providers = list(providers) if providers is not None else [OpenWeatherProvider(), MGMProvider()]
        self.fallback = fallback or MockWeatherProvider()
        self.last_error: Optional[str] = None

    def get_current(self, lat: float = 40.19, lon: float = 29.06) -> WeatherData:
        for p in self.providers:
            if not p.available:
                continue
            try:
                return p.get_current(lat, lon)
            except WeatherError as e:
                self.last_error = f"{p.name}: {e}"
        d = self.fallback.get_current(lat, lon)
        d.is_fallback = True
        return d

    def get_forecast(self, lat: float = 40.19, lon: float = 29.06, hours: int = 24) -> List[WeatherData]:
        for p in self.providers:
            if not p.available:
                continue
            try:
                return p.get_forecast(lat, lon, hours)
            except WeatherError as e:
                self.last_error = f"{p.name}: {e}"
        out = self.fallback.get_forecast(lat, lon, hours)
        for d in out:
            d.is_fallback = True
        return out

    def expected_rain_mm(self, lat: float = 40.19, lon: float = 29.06, hours: int = 24) -> float:
        return round(sum(d.rain_mm for d in self.get_forecast(lat, lon, hours)), 2)


if __name__ == "__main__":
    print(WeatherService().get_current())
